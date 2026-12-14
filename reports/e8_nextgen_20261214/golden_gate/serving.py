"""Stock E8 short prepared scatter + attention smoke, 28-core topology."""
from replay import *
import os,time
repo=here.parents[2]
work=base/'slot-02'
image='sha256:4f78ac408902e0f63baf2294da86bfde62211788492cffb8f54026d9238214bc'
lib=Path('/usr/local/Ascend/cann-9.2.1/x86_64-linux/simulator/dav_3510/lib')
cfg=Path('/home/dmin/work/e8_pipeline_evolution_20261210/wave5/shared/model-configs/logging-off/config.json')
docker=['docker','run','--rm','--pull','never','--network','none','--label','e8.owner='+owner,'--user',f'{os.getuid()}:{os.getgid()}','-e','HOME=/tmp','--mount',f'type=bind,source={repo},target=/src,readonly','--mount',f'type=bind,source={work},target=/job']
topo=work/'build/camodel-config-28/config_stars.json'
if not topo.exists():
    subprocess.run(docker+['--name','e8-golden-slot02-config','--mount',f'type=bind,source={work}/build,target=/workspace/build','--entrypoint','python3',image,'/src/scripts/camodel_config.py','28'],check=True)
runner=work/'build/bin/test_e8_serving_sim'
elf=sha(work/'build/lib/libtq_e8_serving.so')
admitted('slot-02',elf)
tag='serving-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
mirror=here/'slot-02'/tag
mirror.mkdir()
cmd=docker+['--name','e8-golden-'+tag.lower(),'--label','e8.elf='+elf,'-e','TQ_CAMODEL_AIC_CORES=28','--mount',f'type=bind,source={topo},target={lib}/config_stars.json,readonly','--mount',f'type=bind,source={cfg},target={lib}/config.json,readonly','--workdir','/job/build','--entrypoint','bash',image,'/src/scripts/container_entrypoint.sh','bash','-ec', 'bin/test_e8_serving_contract && bash /src/scripts/check_e8_serving_short.sh /job/build/bin/test_e8_serving_sim 28 /job/runs --smoke']
save(mirror/'COMMAND.json',dict(argv=cmd,elf=elf,runner=sha(runner),config=sha(cfg),stars=sha(topo),reader=sha(work/'build/lib/libtq_e8_reader.so')))
start=time.monotonic()
with (mirror/'console.log').open('w') as stream:
    r=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
log=(mirror/'console.log').read_text(errors='replace')
success=not r.returncode and 'PASS E8 serving' in log and 'packet_byte_mismatches=0 scale_mismatches=0 guards=PASS drain=PASS' in log
result=dict(suite='E8 serving',exit=r.returncode,status='PASS' if success else 'FAIL',elf=elf,wall_s=time.monotonic()-start,summary=[l for l in log.splitlines() if 'PASS' in l])
save(mirror/'RESULT.json',result)
print(tag,result,flush=True)
assert success,log[-1000:]
