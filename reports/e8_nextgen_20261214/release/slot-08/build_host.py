from pathlib import Path
import subprocess,time,json,hashlib,shutil
h=Path('/home/dmin/work/e8_release_20261214/slot-08');windows=Path('/mnt/c/Ascend/turboquant-core/reports/e8_nextgen_20261214/release/slot-08');image='sha256:4f78ac408902e0f63baf2294da86bfde62211788492cffb8f54026d9238214bc';name='e8-release-slot08-host-build'
build='source /usr/local/Ascend/cann-9.2.1/set_env.sh; g++ -std=c++17 -O2 -Wall -Wextra -Werror -I/usr/local/Ascend/cann-9.2.1/include /host/e8_fullorbit_runner_rot_hybrid.cpp -L/usr/local/Ascend/cann-9.2.1/lib64 -L/usr/local/Ascend/cann-9.2.1/tools/simulator/dav_3510/lib -Wl,--allow-shlib-undefined -lascendcl -Wl,--no-as-needed -lruntime_camodel -lnpu_drv_camodel -lmodel_top -Wl,--as-needed -ldl -pthread -o /host/e8_fullorbit_runner_rot_hybrid; readelf -d /host/e8_fullorbit_runner_rot_hybrid > /host/READELF_DYNAMIC.txt; nm -D --defined-only /host/e8_fullorbit_runner_rot_hybrid > /host/DYNAMIC_DEFINED.txt'
cmd=['docker','run','--rm','--network','none','--name',name,'--mount',f'type=bind,source={h},target=/host','--entrypoint','bash',image,'-ec',build];t=time.monotonic()
try:
 r=subprocess.run(cmd,capture_output=True,timeout=90);code=r.returncode;output=r.stdout+r.stderr
except subprocess.TimeoutExpired as e:
 subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=10);code=124;output=(e.stdout or b'')+(e.stderr or b'')
(h/'HOST_BUILD.log').write_bytes(output)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt={'status':'STRICT_HOST_BUILD_PASS' if code==0 else 'STRICT_HOST_BUILD_FAIL','exit_code':code,'seconds':time.monotonic()-t,'cap_seconds':90,'command':cmd,'source_sha256':sha(h/'e8_fullorbit_runner_rot_hybrid.cpp'),'abi_sha256':sha(h/'e8_fullorbit_abi.h'),'model_launched':False}
if code==0:
 receipt['runner_sha256']=sha(h/'e8_fullorbit_runner_rot_hybrid');dynamic=(h/'READELF_DYNAMIC.txt').read_text();symbols=(h/'DYNAMIC_DEFINED.txt').read_text();required=['libascendcl.so','libruntime_camodel.so','libnpu_drv_camodel.so','libmodel_top.so'];receipt['four_model_libraries_present']=all(x in dynamic for x in required);receipt['runpath_present']='RUNPATH' in dynamic or 'RPATH' in dynamic;receipt['regex_dynamic_symbols_present']='regex' in symbols or '_Scanner' in symbols
 assert receipt['four_model_libraries_present'] and not receipt['runpath_present'] and not receipt['regex_dynamic_symbols_present']
(h/'HOST_BUILD_RECEIPT.json').write_text(json.dumps(receipt,indent=2))
for p in h.glob('*'):
 if p.is_file() and p.suffix in ('.log','.json','.txt'):shutil.copy2(p,windows/p.name)
print(json.dumps(receipt,indent=2));raise SystemExit(code)
