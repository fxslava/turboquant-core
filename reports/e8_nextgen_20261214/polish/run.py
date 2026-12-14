"""WSL launch of one reviewed device ELF on the frozen serial one-triplet runtime."""
import argparse, datetime, hashlib, json, os, re, shutil, subprocess
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
POOL=HERE.parent/"pool"
BASE=Path('/home/dmin/work/e8_nextgen_20261214')
WORK=Path('/home/dmin/work/e8_polish_20261214')
OLD=HERE.parents[1]/'e8_pipeline_evolution_20261210'/'wave6/slot-02/rot-hybrid-host-v1'
OUTER=Path('/home/dmin/work/e8_pipeline_evolution_20261210/wave4/shared-harness/shared_outer.py')
OWNER='codex_e8_polish_20261214'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def save(path,data):path.write_text(json.dumps(data,indent=2)+'\n')

def verify(actual,n):
    f=BASE/'fixtures'
    labels=np.fromfile(actual/'actual_labels_u16.bin',np.uint16)
    sigma=np.fromfile(actual/'actual_sigma_f32.bin',np.float32)
    assert len(labels)==512*n and len(sigma)==16*n and max(labels)<56881
    assert np.all(np.isfinite(sigma)) and min(sigma)>0
    book=np.fromfile(f/'codebook_scaled_f32.bin',np.float32).reshape(-1,8)
    y=(book[labels].reshape(-1,256)*sigma[:,None]).view(np.uint32)
    y=((y+0x7fff+((y>>16)&1))&np.uint32(0xffff0000)).view(np.float32)
    gold=np.fromfile(f/'reconstruction_f32.bin',np.float32).reshape(-1,256)[:16*n]
    x,b=y.astype(float),gold.astype(float)
    xn,bn=np.linalg.norm(x,axis=1),np.linalg.norm(b,axis=1)
    co=np.divide((x*b).sum(1),xn*bn,out=((xn==0)&(bn==0)).astype(float),where=xn*bn>0)
    rel=np.linalg.norm(x-b,axis=1)/np.where(bn>0,bn,1)
    diff=np.flatnonzero(labels!=np.fromfile(f/'labels_u16.bin',np.uint16)[:512*n])
    assert sha(actual/'actual_aux_u8.bin')==sha(f/'aux.bin')
    return dict(cosine=float(co.min()),max_relative_l2=float(rel.max()),bf16_diff=int((y.view(np.uint32)!=gold.view(np.uint32)).sum()),
                label_diff=len(diff),first_label_diffs=diff[:10].tolist(),sigma_diff=int((sigma!=np.fromfile(f/'sigma_f32.bin',np.float32)[:16*n]).sum()))

def run(name,slot,library,elf,ub,n,trace):
    assert 1<=n<=8 and 0<ub<=221184 and ub%32==0 and sha(library)==elf
    reg=read(Path('/mnt/c/Ascend/ascend-wsl-registry.json'))
    lease=next(t for t in reg['slots'] if t['id']==slot)
    assert lease['owner']==OWNER and lease['model_admission'] and elf in lease['reviewed_pool_elf']
    assert sha(library)==read(HERE/slot/('isa-'+name)/'isa.json')['so_sha256']
    assert library.is_relative_to(WORK/slot)
    drv=BASE/'slot-02/e8_fullorbit_runner_rot_hybrid'
    assert sha(drv)==read(POOL/'slot-02/HOST_BUILD_RECEIPT.json')['runner_sha256']
    for k,v in read(POOL/'HOST.json')['sha256'].items():assert sha(BASE/'fixtures'/k)==v
    tag=f'{name}-n{n}-'+('trace' if trace else 'primary')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path=WORK/slot/'runs'/(tag+'-'+stamp)
    actual=path/'actual'
    actual.mkdir(parents=True)
    mirror=HERE/'results'/name/path.name
    mirror.mkdir(parents=True)
    original=read(OLD/('CASE4_FULLLOG_COMMAND.json' if trace else 'CASE1_COMMAND.json'))
    cmd=original['argv']
    # Unchanged supervisor enforces this prefix. Physical isolation uses slot paths and labels.
    container='e8-wave4-slot01-run-polish-'+path.name.lower()
    cmd[cmd.index('--name')+1]=container
    labels={'e8.owner':OWNER,'e8.run':path.name,'e8.elf':elf,'e8.scope':'polish','e8.lane':slot}
    mounts={'/out':actual,'/candidate':library.parent,'/common':drv.parent,'/fixtures':BASE/'fixtures'}
    for idx,value in enumerate(cmd):
        if value.startswith('type=bind'):
            dst=value.split('target=')[1].split(',')[0]
            if dst in mounts:cmd[idx]=f'type=bind,source={mounts[dst]},target={dst}'+('' if dst=='/out' else ',readonly')
        elif value.startswith('E8_DYNAMIC_UB_BYTES='):cmd[idx]='E8_DYNAMIC_UB_BYTES='+str(ub)
        elif value.startswith('E8_KERNEL_LIBRARY='):cmd[idx]='E8_KERNEL_LIBRARY=/candidate/'+library.name
        elif value.startswith('e8.'):
            k=value.split('=')[0]
            cmd[idx]=k+'='+labels[k]
    cmd[-1]=str(n)
    job=dict(argv=cmd,container_name=container,labels=labels,runner=sha(drv),elf=elf,slot=slot,strips=n,trace=trace,ub=ub)
    save(path/'COMMAND.json',job)
    save(mirror/'COMMAND.json',job)
    outer=['timeout','--signal=TERM','--kill-after=5s','175s','python3',str(OUTER),'--mode','docker','--command-json',str(path/'COMMAND.json')]
    print('START',tag,path,flush=True)
    with (mirror/'console.log').open('w') as stream:
        r=subprocess.run(outer,cwd=path,stdout=stream,stderr=subprocess.STDOUT)
    log=(mirror/'console.log').read_text(errors='replace')
    result=dict(name=name,slot=slot,n=n,trace=trace,status='FAIL',exit=r.returncode,native=str(actual),outer_command=outer,elf=elf,runner=sha(drv))
    try:
        assert not r.returncode, log[-900:]
        assert 'Run in serial mode' in log and 'num_vec_core=2' in log
        def records(key):return [json.loads(x[len(key):]) for x in log.splitlines() if x.startswith(key)]
        outer=json.loads(next(x for x in log.splitlines() if x.startswith('{"shared_outer"')))
        assert outer['shared_outer']=='PASS' and outer['child_exit']==0
        assert not any(records('FINALIZED ')[0].values())
        roles=records('FINALIZED_ROLE ')
        assert len(roles)==3
        t=max(x['done'] for x in roles)-min(x['start'] for x in roles)
        assert t==records('WAVE5_FINALIZED_TICKS ')[0]['active_core_ticks']
        phase={x:float(t) for x,t in re.findall(r'PHASE (\w+) steady_seconds=([\d.]+)',log)}
        seconds={k:round(phase[k+'_end']-phase[k+'_begin'],9) for k in ('oracle_prepare','runtime_setup','device_measurement','copyout_teardown','postclose_output_verification')}
        numerical=records('WAVE5_FULL_COMPLETE ')[0]
        audit=verify(actual,n)
        result.update(roles=roles,active=t,total=int(re.search(r'Total tick: *(\d+)',log)[1]),outer=outer,phase_s=seconds,numerical=numerical,audit=audit)
        assert audit['cosine']>=.995 and audit['max_relative_l2']<=1/128 and numerical['guard_errors']==numerical['exception_count']==0
        assert sha(library)==elf and not any(x.stat().st_size for x in actual.glob('excp_log*.dump'))
        baseline=read(POOL/'MEASUREMENTS.json')['late']['primary'][str(n)]
        for file in ('actual_labels_u16.bin','actual_sigma_f32.bin'):
            assert (actual/file).read_bytes()==(POOL/baseline['evidence']).with_name(file).read_bytes()
        assert audit['bf16_diff']==audit['label_diff']==0
        result.update(status='PASS',identical_late_labels_and_sigma=True)
    finally:
        for x in actual.glob('actual_*.bin'):shutil.copyfile(x,mirror/x.name)
        save(mirror/'RESULT.json',result)
        print(tag,result.get('active'),result.get('total'),result['status'],result.get('audit'),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    for arg in ['name','slot','library','elf']:a.add_argument(arg)
    a.add_argument('ub',type=int)
    a.add_argument('cases',nargs='+')
    opts=a.parse_args()
    for k in opts.cases:run(opts.name,opts.slot,Path(opts.library).resolve(),opts.elf,opts.ub,int(k.rstrip('t')),k.endswith('t'))
