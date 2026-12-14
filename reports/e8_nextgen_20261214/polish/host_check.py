"""Host-only oracle, guarded layout and stable tie tests. No runtime resources."""
import itertools, json, hashlib, sys, time
from pathlib import Path
import numpy as np
start=time.perf_counter()
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import projection as p
pool=here.parent/'pool'
fixtures=Path('/home/dmin/work/e8_nextgen_20261214/fixtures')
read=lambda path:json.loads(path.read_text())
for f,h in read(pool/'HOST.json')['sha256'].items():
    assert hashlib.sha256((fixtures/f).read_bytes()).hexdigest()==h
t=time.perf_counter()
labels,sigma,y,winners=p.reference(p.raw)
reference=time.perf_counter()-t
for name,arr,dtype in [('labels_u16',labels,np.uint16),('sigma_f32',sigma,np.float32),('reconstruction_f32',y,np.float32),('reference_channels_u32',winners,np.uint32)]:
    assert arr.astype(dtype).tobytes()==(fixtures/(name+'.bin')).read_bytes()
assert np.array_equal(p.rank(p.book),np.arange(56881))
q=np.fromfile(fixtures/'normalized_f32.bin',np.float32).reshape(-1,8,4,64)
for lane in q:
    buf=np.full(8*264+64,0x5a5a5a5a,np.uint32)
    dst=np.arange(64)%8*264+np.arange(64)//8
    for row in range(8):
        for vec in range(4):
            buf[dst+row*32+vec*8]=lane[row,vec].view(np.uint32)
    view=buf[:8*264].reshape(8,264)
    assert np.array_equal(view[:,:256].T,lane.reshape(-1,8).view(np.uint32))
    assert np.all(view[:,256:]==0x5a5a5a5a) and np.all(buf[-64:]==0x5a5a5a5a)
    idx=(np.arange(64)*8)&63
    assert np.array_equal(np.arange(8).repeat(8)[idx][:8],np.arange(8))
def check(a):
    x=abs(a)
    k=np.broadcast_to(np.arange(8),a.shape).copy()
    for phase in range(8):
        for i in range(phase&1,7,2):
            s=x[:,i]<x[:,i+1]
            for arr in (x,k):
                arr[s,i],arr[s,i+1]=arr[s,i+1],arr[s,i]
    assert np.array_equal(k,np.argsort(-abs(a),axis=1,kind='stable'))
    return len(a)
perms=check(np.array(list(itertools.permutations(range(8))),dtype=np.float32))
ties=check(np.array(list(itertools.product([-1.,-0.,0.,1.],repeat=8)),dtype=np.float32))
regular=check(q.reshape(-1,8))
r=dict(reference_s=reference,host_check_s=time.perf_counter()-start,regular=regular,distinct_permutations=perms,
       signed_tie_and_zero_patterns=ties,book_inverse=len(p.book),guarded_soa_halves=len(q),staged_sha256=read(pool/'HOST.json')['sha256'])
(here/'HOST.json').write_text(json.dumps(r,indent=2))
print({k:v for k,v in r.items() if k!='staged_sha256'})
