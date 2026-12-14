"""Recheck immutable archived results, timing and compiler evidence. Run in Ubuntu-22.04."""
from collections import Counter
import csv, json, re, sys, gzip
import numpy as np
from run import HERE as root, POOL as pool, BASE, read, save, verify, sha

variants=['baseline','norm','cluster','combined','balanced','drain','sorted']
base=read(pool/'MEASUREMENTS.json')['late']
strict='--partial' not in sys.argv
summary={}
rows=[]
for idx,name in enumerate(variants):
    slot='slot-0'+str(idx)
    src=root/slot if idx else pool/'slot-01'
    ident=read(src/('isa-'+(name if idx else 'late'))/'isa.json')
    receipt=read(src/'BUILD_RECEIPT.json')
    assert all(sha(src/'source'/f)==h for f,h in receipt['source_files'].items())
    assert sha(src/'build.log')==receipt['log_sha256']
    assert receipt['cleanup_confirmed'] and receipt['status']=='STRICT_BUILD_PASS'
    log=(src/'build.log').read_text()
    frames=np.array(re.findall(r'Total stack argument size: (\d+) bytes, Stack size: (\d+) bytes, VReg number: (\d+), MaskReg\(PReg\) number: (\d+)',log),int)
    assert len(frames) and not frames[:,:2].any()
    static=dict(frame_count=len(frames),peak_v=int(max(frames[:,2])),peak_p=int(max(frames[:,3])),stack_max=int(max(frames[:,1])),ub=58368)
    if idx:
        review=read(root/'review'/(slot+'-'+name+'.json'))
        assert review['elf']==ident['so_sha256'] and review['ub_bytes_per_lane']==58368
        assert review['vf_frames_bytes']=={'0':len(frames)}
    raw=root/(name+'-analyzer.json')
    files=(read(raw) if raw.exists() else json.loads(gzip.decompress(raw.with_suffix('.json.gz').read_bytes())))['files']
    counts=Counter()
    for f in files:
        assert not f['source']['had_parse_errors']
        counts.update(f['summary']['by_code'])
    static['codes']=dict(sorted(counts.items()))
    static['raw']={k:sum(f['summary'][k] for f in files) for k in ('fatal','warning','info')}
    m=summary[name]=dict(elf=ident['so_sha256'],static=static,primary={},trace={})
    if not idx:
        results=[(pool/r['evidence'],r) for k in ['primary','trace'] for r in base[k].values()]
    else:
        results=[(f,read(f)) for f in sorted((root/'results'/name).glob('*/RESULT.json'))]
    for f,r in results:
        n=r['n']
        kind='trace' if r['trace'] else 'primary'
        assert r['status']==r['outer']['shared_outer']=='PASS' and r['exit']==0
        assert r['elf']==m['elf'] and r['runner']==base['primary']['8']['runner']
        assert r['active']==max(x['done'] for x in r['roles'])-min(x['start'] for x in r['roles'])
        assert len(r['roles'])==3 and r['numerical']['completed'] and r['numerical']['labels']==n*512
        assert r['numerical']['guard_errors']==r['numerical']['exception_count']==0
        a=verify(f.parent,n)
        assert a['cosine']>=.995 and a['max_relative_l2']==a['bf16_diff']==a['label_diff']==0
        for filename in ['actual_labels_u16.bin','actual_sigma_f32.bin']:
            assert sha(f.with_name(filename))==sha((pool/base['primary'][str(n)]['evidence']).with_name(filename))
        ulp=np.fromfile(f.with_name('actual_sigma_f32.bin'),np.uint32).astype('i8')-np.fromfile(BASE/'fixtures/sigma_f32.bin',np.uint32)[:n*16]
        assert {int(i):int(ulp[i]) for i in np.flatnonzero(ulp)}==({112:-1} if n==8 else {})
        row=dict(variant=name,mode=kind,n=n,active_ticks=r['active'],total_ticks=r['total'],
                 wall_s=round(r['outer']['wall_seconds'],6),**{k+'_s':v for k,v in r['phase_s'].items()},
                 cosine=a['cosine'],worst_relative_l2=a['max_relative_l2'],label_diff=a['label_diff'],bf16_diff=a['bf16_diff'],
                 sigma_diff_direct=0,sigma_diff_frozen=a['sigma_diff'],guard_errors=0,exceptions=0,
                 evidence=str(f.relative_to(root)) if idx else '../pool/'+r['evidence'])
        rows.append(row)
        assert n not in m[kind]
        m[kind][n]=row
        if r['trace']:
            af=(root if idx else pool)/((name if idx else 'late')+f'-n{n}-analysis.json')
            if not strict and not af.exists():continue
            t=read(af)
            assert t['active']==r['active'] and t['total']==r['total'] and t['elf']==m['elf']
            assert len(t['cube']['mmad'])==4*n and len(t['cube']['boot'])==1 and len(t['cube']['rotation'])==n
            assert not t['cube']['projection']
            if n==8:
                v=t['mean_vf']
                stages=dict(snapshot=v['SnapshotVF'],norm=sum(x for k,x in v.items() if k.startswith('Normalize') or k in ('SigmaPackVF','QuerySoAVF')),
                            canonical=v['CanonicalVF'],mips=v['MipsVF'],restore=v['RestoreVF'],lookup=v['LookupVF'],outside=v['outside'])
                assert abs(sum(stages.values())-v['interval'])<.01
                stages['interval']=v['interval']
                m.update(stages=stages,paired_deltas=t['interior_label_delta'],vfs=len(t['lanes'][0]['vf'])//8,
                         aiv_tail=max(x['done'] for x in r['roles'])-r['roles'][0]['done'])
    if strict:
        assert set(m['primary'])=={1,2,3,4,5,8}
        assert set(m['trace'])==({1,2,4,8} if idx else {1,8})
        assert all(m['primary'][n]['active_ticks']==r['active_ticks'] for n,r in m['trace'].items())
    if 8 in m['primary']:
        slope=(m['primary'][8]['active_ticks']-m['primary'][4]['active_ticks'])/4
        m.update(marginal=slope,percent_saved=100*(1-slope/11211.75),n8_percent_saved=100*(1-m['primary'][8]['active_ticks']/98851))
    print(name,m.get('marginal'),m.get('percent_saved'),m.get('vfs'),static['raw'],m.get('stages'))
if strict:
    save(root/'MEASUREMENTS.json',summary)
    with (root/'TIMINGS.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda a:(variants.index(a['variant']),a['mode'],a['n'])))
