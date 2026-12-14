"""Run stock CTests in isolation with full geometry. Model core count uses the repo helper."""
from replay import *
import os,time
repo=here.parents[2]
work=base/'slot-01'
image='sha256:4f78ac408902e0f63baf2294da86bfde62211788492cffb8f54026d9238214bc'
lib=Path('/usr/local/Ascend/cann-9.2.1/x86_64-linux/simulator/dav_3510/lib')
cfg=Path('/home/dmin/work/e8_pipeline_evolution_20261210/wave5/shared/model-configs/logging-off/config.json')
docker=['docker','run','--rm','--pull','never','--network','none','--label','e8.owner='+owner,'--user',f'{os.getuid()}:{os.getgid()}','-e','HOME=/tmp','--mount',f'type=bind,source={repo},target=/workspace,readonly','--mount',f'type=bind,source={work},target=/job']
topo=work/'build/camodel-config-8/config_stars.json'
if not topo.exists():
    subprocess.run([x.replace('target=/workspace,','target=/src,') for x in docker]+['--name','e8-golden-slot01-config','--mount',f'type=bind,source={work}/build,target=/workspace/build','--entrypoint','python3',image,'/src/scripts/camodel_config.py','8'],check=True)
for suite in sys.argv[1:]:
    stem={'prefill_strip':'prefill','prefill_nz':'prefill_nz','scatter':'scatter'}[suite]
    runner=work/f'build/bin/test_golden_{suite}_sim'
    library=work/f'build/lib/libtq_{stem}_sim.so'
    elf=sha(library)
    admitted('slot-01',elf)
    tag='lm4-'+suite+'-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    mirror=here/'slot-01'/tag
    mirror.mkdir()
    cmd=docker+['--name','e8-golden-'+tag.lower(),'--label','e8.elf='+elf,'-e','TQ_CAMODEL_AIC_CORES=8','--mount',f'type=bind,source={topo},target={lib}/config_stars.json,readonly','--mount',f'type=bind,source={cfg},target={lib}/config.json,readonly','--workdir','/job/build','--entrypoint','bash',image,'/workspace/scripts/container_entrypoint.sh','ctest','-V','-R',f'^sim_golden_{suite}$','--timeout','900','--no-tests=error']
    launch=dict(argv=cmd,elf=elf,runner=sha(runner),config=sha(cfg),stars=sha(topo))
    save(mirror/'COMMAND.json',launch)
    start=time.monotonic()
    with (mirror/'console.log').open('w') as stream:
        r=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
    log=(mirror/'console.log').read_text(errors='replace')
    success=not r.returncode and '100% tests passed' in log and ('PASS scatter:' if suite=='scatter' else 'PASS prefill (') in log
    result=dict(suite=suite,exit=r.returncode,status='PASS' if success else 'FAIL',elf=elf,wall_s=time.monotonic()-start,summary=[l for l in log.splitlines() if any(k in l for k in ['bit-exact','PASS ','scale cache','step A','step B','Total tick','zero-row'])])
    assert sha(library)==elf and sha(runner)==launch['runner']
    save(mirror/'RESULT.json',result)
    print(tag,result,flush=True)
    assert success,log[-1000:]
