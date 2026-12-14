"""One strict pinned repaired-candidate build. No kernel execution."""
import hashlib
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time

HERE=Path(__file__).resolve().parent
NATIVE=Path('/home/dmin/work/e8_nextgen_20261214/slot-01')
SRC=NATIVE/'source-early';BUILD=NATIVE/'build-early';BUILD.mkdir(exist_ok=True)
IMAGE='sha256:4f78ac408902e0f63baf2294da86bfde62211788492cffb8f54026d9238214bc'
NAME='e8-pool-slot01-early-build'

assert not any(BUILD.iterdir()),'One fresh repaired build only'
command=['docker','run','--rm','--pull','never','--network','none','--name',NAME,
    '--user',f'{os.getuid()}:{os.getgid()}','--mount',f'type=bind,src={SRC},dst=/source,readonly',
    '--mount',f'type=bind,src={BUILD},dst=/build','--entrypoint','bash',IMAGE,'-ec',
    'source /usr/local/Ascend/cann-9.2.1/set_env.sh; cmake -S /source -B /build/cmake -DCMAKE_CXX_COMPILER=g++; cmake --build /build/cmake --parallel 2']
start=last=time.monotonic();reason=None
with (BUILD/'build.log').open('xb') as log:
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
    selector=selectors.DefaultSelector();selector.register(process.stdout,selectors.EVENT_READ)
    while True:
        now=time.monotonic()
        if now-start>300 or now-last>90:
            reason='wall300' if now-start>300 else 'no_output90'
            subprocess.run(['docker','stop','--time','2',NAME],capture_output=True,timeout=10)
            os.killpg(process.pid,signal.SIGTERM);break
        for key,_ in selector.select(1):
            data=os.read(key.fd,65536)
            if data:log.write(data);log.flush();last=time.monotonic()
            else:selector.unregister(key.fileobj)
        (BUILD/'progress.json').write_text(json.dumps(dict(phase='strict_repair_build',elapsed=time.monotonic()-start,no_output=time.monotonic()-last,pid=process.pid,wall_cap=300,no_output_cap=90)))
        if process.poll() is not None and not selector.get_map():break
    code=process.wait(timeout=10)
exists=subprocess.run(['docker','inspect',NAME],capture_output=True,timeout=10).returncode==0
if exists:subprocess.run(['docker','rm','-f',NAME],capture_output=True,timeout=10)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt=dict(status='STRICT_BUILD_PASS' if code==0 and reason is None else 'STRICT_BUILD_FAIL',exit_code=code,stop_reason=reason,
    wall_seconds=time.monotonic()-start,wall_cap=300,no_output_cap=90,command=command,image=IMAGE,
    cleanup_confirmed=not exists,source_files={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*') if p.is_file()},
    log_sha256=sha(BUILD/'build.log'))
(BUILD/'BUILD_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
(HERE/'EARLY_BUILD_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
(HERE/'early_build.log').write_bytes((BUILD/'build.log').read_bytes())
print(json.dumps({k:v for k,v in receipt.items() if k not in ['command','source_files']}))
raise SystemExit(0 if receipt['status']=='STRICT_BUILD_PASS' else 1)










