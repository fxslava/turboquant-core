"""Replay admitted ELF and runner pairs on the frozen regular E8 goldens."""
from pathlib import Path
import numpy as np
import datetime,sys,json,subprocess,re,shutil,hashlib
here=Path(__file__).resolve().parent
release=here.parent/'release'
polish=here.parent/'polish'
sys.path.insert(0,str(release))
from run import verify, OUTER, sha, read, save
base=Path('/home/dmin/work/e8_golden_20261214')
owner='codex_e8_golden_20261214'

def admitted(slot,elf):
    reg=read(Path('/mnt/c/Ascend/ascend-wsl-registry.json'))
    lease=next(r for r in reg['slots'] if r['id']==slot)
    assert lease['owner']==owner and lease['generation']==11 and lease['model_admission'] and elf in lease['reviewed_pool_elf']

def launch(name,n):
    grouped=name=='scatter'
    arch=release if grouped else polish
    source,=(arch/'results'/name).glob(f'{name}-n{n}-primary-2*/COMMAND.json')
    job=read(source)
    slot=job['slot']
    admitted(slot,job['elf'])
    assert job['ub']==58368 and not job['trace'] and job['strips']==n
    cmd=job['argv']
    tag=f'golden-{name}-{n}-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    mirror=here/slot/tag
    actual=base/slot/'runs'/tag/'actual'
    mirror.mkdir(parents=True)
    actual.mkdir(parents=True)
    job['container_name']='e8-wave4-slot01-run-'+tag.lower()
    cmd[cmd.index('--name')+1]=job['container_name']
    job['labels'].update({'e8.owner':owner,'e8.scope':'golden','e8.run':tag})
    mounts={}
    for i,x in enumerate(cmd):
        if x.startswith('e8.'):
            k=x.split('=')[0]
            cmd[i]=k+'='+job['labels'][k]
        if x.startswith('type=bind'):
            src,dst=x.split('source=')[1].split(',target=')
            if dst=='/out':cmd[i]=f'type=bind,source={actual},target=/out'
            else:
                assert dst.endswith(',readonly')
                mounts[dst.split(',')[0]]=Path(src)
    library=mounts['/candidate']/'libe8_candidate.so'
    runner=mounts['/common']/'e8_fullorbit_runner_rot_hybrid'
    f=mounts['/fixtures']
    assert sha(library)==job['elf'] and sha(runner)==job['runner']
    spec=read(release/'FIXTURES.json')['cases']['scatter'+str(n)] if grouped else read(here.parent/'pool/HOST.json')
    assert all(sha(f/k)==v for k,v in spec['sha256'].items())
    save(mirror/'COMMAND.json',job)
    print(tag,flush=True)
    with (mirror/'console.log').open('w') as stream:
        r=subprocess.run(['timeout','-k','5s','175s','python3',str(OUTER),'--mode','docker','--command-json',str(mirror/'COMMAND.json')],cwd=actual.parent,stdout=stream,stderr=subprocess.STDOUT)
    log=(mirror/'console.log').read_text(errors='replace')
    assert not r.returncode, log[-800:]
    def rows(k):return [json.loads(l[len(k):]) for l in log.splitlines() if l.startswith(k)]
    outer=json.loads(next(l for l in log.splitlines() if l.startswith('{"shared_outer"')))
    assert outer['shared_outer']=='PASS' and not outer['child_exit'] and not any(rows('FINALIZED ')[0].values())
    assert 'Run in serial mode' in log and 'num_vec_core=2' in log and not any(p.stat().st_size for p in actual.glob('excp_log*.dump'))
    roles=rows('FINALIZED_ROLE ')
    assert len(roles)==3 and {x['role'] for x in roles}=={0,1,2} and all(x['block']==0 for x in roles)
    ticks=max(x['done'] for x in roles)-min(x['start'] for x in roles)
    assert ticks==rows('WAVE5_FINALIZED_TICKS ')[0]['active_core_ticks']
    num=rows('WAVE5_FULL_COMPLETE ')[0]
    assert num['completed'] and num['guard_errors']==num['exception_count']==num['label_mismatches']==0
    audit=verify(actual,n,f)
    assert audit['cosine']>=.995 and audit['max_relative_l2']==audit['bf16_diff']==audit['label_diff']==0
    sigma=(actual/'actual_sigma_f32.bin').read_bytes()
    gs=np.fromfile(f/'sigma_f32.bin','<u4')[:16*n]
    ds=np.frombuffer(sigma,'<u4')
    delta=[[int(i),int(ds[i])-int(gs[i]),hex(gs[i]),hex(ds[i])] for i in np.flatnonzero(ds!=gs)]
    assert delta==([[112,-1,'0x3f805790','0x3f80578f']] if n==8 else [])
    ref,=(polish/'results/sorted').glob(f'sorted-n{n}-primary-2*')
    for k in ('actual_labels_u16.bin','actual_sigma_f32.bin'):
        assert sha(actual/k)==sha(ref/k)
    if grouped:
        cache=bytearray((f/'expected_cache.bin').read_bytes())
        if n==8:
            s=spec['slots'][14]
            offset=(spec['region']*4+s//64)*4352+4096+4*(s%64)
            cache[offset:offset+4]=sigma[448:452]
        assert len(cache)==139264 and cache==(actual/'actual_cache_u8.bin').read_bytes()
    times={k:float(v) for k,v in re.findall(r'PHASE (\w+) steady_seconds=([\d.]+)',log)}
    seconds=lambda p:times[p+'_end']-times[p+'_begin']
    for p in actual.glob('actual_*.bin'):shutil.copyfile(p,mirror/p.name)
    assert sha(library)==job['elf'] and sha(runner)==job['runner']
    result=dict(status='PASS',name=name,slot=slot,n=n,active=ticks,total=int(re.search(r'Total tick: *(\d+)',log)[1]),outer=outer,
        oracle_prepare_s=seconds('oracle_prepare'),wall_no_oracle_s=outer['wall_seconds']-seconds('oracle_prepare'),device_s=seconds('device_measurement'),
        native=str(actual),roles=roles,elf=job['elf'],runner=job['runner'],audit=audit,scale=delta,guard_errors=num['guard_errors'],frozen_device_bytes=True,full_packet=grouped)
    save(mirror/'RESULT.json',result)
    print(name,n,'PASS',ticks,audit,flush=True)
if __name__=='__main__':
    for n in (list(map(int,sys.argv[2:])) or [1,2,4,8]):launch(sys.argv[1],n)
