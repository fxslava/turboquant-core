from pathlib import Path
import sys, subprocess, os, hashlib, json
from collections import Counter
import re
name=sys.argv[1]
here=Path(__file__).parent
native=Path('/home/dmin/work/e8_release_20261214/slot-07')/('build-'+name)
obj=native/'cmake/CMakeFiles/e8_candidate.dir/tests/sim/kernel'
out=here/('isa-'+name);out.mkdir(exist_ok=True)
image='sha256:4f78ac408902e0f63baf2294da86bfde62211788492cffb8f54026d9238214bc'
base=['docker','run','--rm','--name','e8-release-slot07-'+name+'-objdump','--pull','never','--network','none','--user',f'{os.getuid()}:{os.getgid()}','--mount',f'type=bind,src={obj},dst=/work,readonly','--entrypoint','/usr/local/Ascend/cann-9.2.1/x86_64-linux/bin/llvm-objdump',image,'-d']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
summary={'name':name,'cmd':base,'so_sha256':sha(native/'cmake/lib/libe8_candidate.so')}
for role in ('cube','vec'):
    p,=obj.glob('*-'+role+'.o')
    dis=subprocess.check_output(base+['/work/'+p.name],timeout=45)
    f=out/(role+'.dis');f.write_bytes(dis)
    ops=Counter(re.findall(r'^\s*[a-f0-9]+:\s+(?:[a-f0-9]{8}\s+){1,2}([^\s]+)',dis.decode(),re.M))
    summary[role]={'sha256':sha(p),'dis_sha256':sha(f),'ops':ops}
(out/'isa.json').write_text(json.dumps(summary,indent=2))
