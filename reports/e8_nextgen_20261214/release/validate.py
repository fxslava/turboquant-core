"""Recheck both archived and fresh outputs and prepare the gate ledger. Run in WSL."""
import json,re,struct,os
from pathlib import Path
from itertools import permutations
from collections import Counter
import numpy as np
from run import HERE,BASE,WORK,read,verify,sha,save
pol=HERE.parent/'polish'
fixtures=read(HERE/'FIXTURES.json')['cases']|read(HERE/'CONTROLS.json')['cases']
events={}
for f in sorted((HERE/'full_log').glob('*.json')):
    d=read(f)
    c,*lanes=[d['aic'],*d['aiv']]
    count=lambda r:[sum(r[k].values()) for k in ('issue_unique','popped','retired')]+[sum(map(len,r['local'].values()))]
    n=d['n']
    assert all(not c['execute_unique'].get(k) for k in ['LOAD_2Dv2','MMAD','FIX_L0C_TO_DST'])
    assert len(c['local'])>=1 and all(len(l['local']['VEC-SCALAR-3'])==18*n for l in lanes)
    final=list(map(max,*[[x[1] for x in l['spans']['MTE3'][::2]] for l in lanes]))
    delta=np.diff(final).tolist()
    events[f.stem]=dict(counts=[count(r) for r in [c]+lanes],labels=final,deltas=delta,bounds=d['inflight_only'])
    if d['case']!='archive':
        spec=fixtures[d['case']]
        origin=set()
        for lane,r in enumerate(lanes):
            for i,op in enumerate(r['dma']):
                target,source=re.search(r'XD:X\d+=(0x\w+), XN:X\d+=(0x\w+)',op).groups()
                size=int(re.search(r'XT:X\d+=(0x\w+)',op)[1],16)&65535
                assert int(source,16)==40544+576*(i//2%2)+512*(i%2)
                assert size==[512,32][i%2]
                slot=spec['slots'][i//2*2+lane]
                off=(spec['region']*4+slot//64)*4352+(4096+4*(slot%64) if i%2 else 64*(slot%64))
                origin.add(int(target,16)-off)
        assert len(origin)==1 and next(iter(origin))%32==0
assert len(events)==17
layout=[(0,8192),(8224,8192),(16448,8192),(24672,8*1056),(33152,256),(33440,256),(33728,256),(34016,2048),(36096,2048),(38176,2048),(40256,256),(40544,544),(41120,544),(41696,13312),(55040,2304)]
for (a,b),(c,d) in zip(layout,layout[1:]):
    assert a%32==b%32==0 and a+b+32<=c
assert 55040+2304+256<=58368<=221184
assert 8224==8192+32 and 576==544+32 and 8224%256 and 576%256
norm=[r*32+v*8+(lane%8)*264+lane//8 for r in range(8) for v in range(4) for lane in range(64)]
assert sorted(norm)==[a*264+i for a in range(8) for i in range(256)]
assert sorted(set((4*i//32)%8 for i in norm[:64]))==list(range(8))
assert sorted(r*256+j*8+k%8+k//8*128 for r in range(8) for j in range(16) for k in range(16))==list(range(2048))
for p in permutations(range(8)):
    assert sorted(64*a for a in p)==list(range(0,512,64))
records=[]
for root in [pol,HERE]:
    archive=root==pol
    for f in sorted((root/'results').glob('*/*/RESULT.json')):
        r=read(f)
        if r['name'] not in ['sorted','scatter']:continue
        n=r['n']
        assert r['status']=='PASS' and r['exit']==0 and r['outer']['shared_outer']=='PASS'
        assert [x['block'] for x in r['roles']]==[0,0,0] and len(set(x['role'] for x in r['roles']))==3
        assert r['active']==max(x['done'] for x in r['roles'])-min(x['start'] for x in r['roles'])
        assert not (r['numerical']['exception_count'] or r['numerical']['guard_errors'])
        cmd=read(f.with_name('COMMAND.json'))
        assert r['elf']==cmd['elf']==read(root.parent/('polish' if r['name']=='sorted' else 'release')/r['slot']/('isa-'+r['name'])/'isa.json')['so_sha256']
        assert cmd['ub']==58368
        case=r.get('case','archive')
        fixture=BASE/'fixtures' if archive else WORK/'fixtures'/case
        if not archive:
            spec=fixtures[case]
            assert all(sha(fixture/k)==v for k,v in spec['sha256'].items())
        a=verify(f.parent,n,fixture)
        assert a['max_relative_l2']==a['bf16_diff']==a['label_diff']==0 and a['cosine']>=.995
        actual=f.with_name('actual_sigma_f32.bin').read_bytes()
        sigma=np.frombuffer(actual,'<u4').astype(int)
        gold=np.fromfile(fixture/'sigma_f32.bin','<u4')[:n*16].astype(int)
        deviations=[[int(i),int(sigma[i]-gold[i]),hex(gold[i]),hex(sigma[i])] for i in np.flatnonzero(sigma!=gold)]
        assert [d[:2] for d in deviations]==([[112,-1]] if n==8 else [])
        if not archive:
            full=f.with_name('actual_cache_u8.bin').read_bytes()
            expected=bytearray((fixture/'expected_cache.bin').read_bytes())
            assert len(full)==len(expected)==139264
            if n==8:
                slot=spec['slots'][14]
                pos=(spec['region']*4+slot//64)*4352+4096+slot%64*4
                expected[pos:pos+4]=actual[448:452]
            assert expected==full and r['cache_mismatches']==0
        mode='STAT' if '-stat-' in f.parent.name else 'FULLLOG' if r['trace'] else 'LOGOFF'
        if r['trace']:assert f.parent.name in events
        records.append(dict(name=r['name'],case=case,mode=mode,n=n,active=r['active'],total=r['total'],wall=r['outer']['wall_seconds']-r['phase_s']['oracle_prepare'],device=r['phase_s']['device_measurement'],runner_prep=r['phase_s']['oracle_prepare'],fixture_oracle=r.get('cpu_oracle_s'),sigma=deviations,accuracy=a,receipt=os.path.relpath(f,HERE)))
assert len(records)==37
save(HERE/'GATES.json',dict(records=records,events=events,ub_ranges=layout,restore_permutations=40320))
with (HERE/'TABLES.md').open('w') as stream:
    def emit(line=''):print(line,file=stream)
    emit('# Sorted and scatter evidence ledger\n')
    emit('Each row links to one supervised serial 1C2V CAModel launch. The archived Sorted runs used separate output streams. Other runs used the full guarded packet allocation. Wall excludes runner oracle preparation. Device is the timed runtime interval. CPU fixture creation occurred separately. Repeated launches reuse their fixture. Contiguous controls reuse the scatter oracle. Archive preparation is recorded in [HOST.json](../pool/HOST.json). All rows passed guard, label and reconstruction checks. FP32 sigma differs only at row 112 of N=8 by −1 ULP.\n')
    emit('| Variant | Case | Mode | N | Active | Total | Wall s | Device s | Runner prep ms | CPU oracle ms |')
    emit('|---|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for x in records:
        prep='shared' if x['fixture_oracle']==None else 'reused' if not x['fixture_oracle'] else '%.3f'%(1000*x['fixture_oracle'])
        emit('| {name} | [{case}]({receipt}) | {mode} | {n} | {active:,} | {total:,} | {wall:.4f} | {device:.4f} | {prep:.3f} | {cpu} |'.format(**x,prep=x['runner_prep']*1000,cpu=prep))
    emit('\n## FULLLOG census for block 0\n')
    emit('Each role shows unique CCU issue identities / popped records / retired records / matched local SET and WAIT pairs. The streams cover different event classes. Each JSON contains counts by opcode and pipeline, including RV records, each local generation as [generation, SET pop, SET retirement, WAIT pop, WAIT retirement], and cross-core operand lists as [popped, retired]. Empty channels mean the stream had no such record. Label deltas use the later of the two label retirements per strip.\n')
    emit('| Trace | AIC | AIV0 | AIV1 | Paired label deltas |')
    emit('|---|---|---|---|---|')
    for k,v in events.items():
        emit('| ['+k+'](full_log/'+k+'.json) | '+' | '.join(' / '.join(map(str,row)) for row in v['counts'])+' | '+(', '.join(map(str,v['deltas'])) or '—')+' |')
print('PASS',len(records),len(events),min(r['accuracy']['cosine'] for r in records),records[-1]['sigma'])
