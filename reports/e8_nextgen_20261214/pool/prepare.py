"""Rebuild frozen references in memory and materialize an isolated, read-only simulation fixture."""
import time, hashlib, sys, json, shutil
from pathlib import Path
import numpy as np
start=time.perf_counter()
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
import projection as p
sys.argv[1:]=['/mnt/c/PipeSim/profiles/ascend950pr.json']
from check_schedule import check
dest=Path('/home/dmin/work/e8_nextgen_20261214/fixtures')
dest.mkdir(exist_ok=True)
def digest(b):return hashlib.sha256(b).hexdigest()
archive=json.loads((out.parent/'projection.json').read_text())
aux=bytearray(13824)
for offset,field,dtype in [(0,p.p[p.project],'<f4'),(512,p.q2[p.unique].T,'<i4'),
                          (1152,p.bias[p.unique],'<f4'),(1248,p.unique,'<u4'),
                          (1344,p.p[p.special,:2],'<f4'),(1536,p.off,'<u4'),
                          (3584,p.base,'<u4'),(12800,p.nib,'<u4')]:
    data=field.astype(dtype).tobytes()
    aux[offset:offset+len(data)]=data
info=p.pack_aux()
assert info==archive['aux'] and digest(aux)==info['sha256']
t=time.perf_counter()
labels,sigma,y,winner=p.reference(p.raw)
assert np.all(np.isfinite(y)) and y.var()>0 and np.all(sigma>0)
for actual,expected in [(labels,p.get('labels_u16',np.uint16)),(sigma,p.get('sigma_f32')),(y.ravel(),p.get('reconstruction_f32')),(winner,p.get('reference_channels_u32',np.uint32))]:
    assert np.array_equal(actual,expected)
reference_seconds=time.perf_counter()-t
a=np.frombuffer(aux, '<f4',128).reshape(16,8)
direct=np.frombuffer(aux,'<f4',8,1344).reshape(4,2)
w=np.zeros((20,8),np.float32)
w[np.searchsorted(p.unique,p.project)]=a
w[np.searchsorted(p.unique,p.special),:2]=direct
bias=np.frombuffer(aux,'<f4',20,1152)
coords=np.frombuffer(aux,'<i4',160,512).reshape(8,20).T
ids=np.frombuffer(aux,'<u4',20,1248)
assert np.array_equal(w,p.p[ids]) and np.array_equal(coords,p.q2[ids]) and np.array_equal(bias,p.bias[ids])
assert np.array_equal(ids,p.unique)
assert np.array_equal(p.rank(p.book),np.arange(56881))
variants={}
for n in range(1,9):
    q,s=p.o.normalize(p.raw[:16*n]@p.pi)
    u,order,sg=p.canonical(q)
    score=p.o.pair_sum(u[:,None,:]*w[None,:,:])+bias
    selected=ids[score.argmax(1)]
    ref=p.rank(p.restore(selected,order,sg))
    assert np.all(ref==labels[:512*n])
    assert np.array_equal(p.o.bf16(p.scaled[ref].reshape(-1,256)*s[:,None]),y[:n*16])
    # Logical halves must cover one and only one row of each output.
    cover=np.full((n,16,32),0x5a,np.uint8)
    for i in range(n):
        for lane in (0,1):
            segment=cover[i,8*lane:8*lane+8]
            assert (segment==0x5a).all()
            segment[:]=lane
    assert (cover!=0x5a).all()
    variants[n]=dict(labels=len(ref),projection_graph=check(n),min_cosine=1.,max_relative_l2=0.)
for src in p.F.glob('*.bin'):shutil.copyfile(src,dest/src.name)
(dest/'aux.bin').write_bytes(aux)
verified={f.name:digest(f.read_bytes()) for f in dest.glob('*.bin')}
report=dict(fixture=str(dest),source=str(p.F),elapsed_host_s=time.perf_counter()-start,reference_s=reference_seconds,
            synthetic_stress_seed=archive['seed'],book_inverse=56881,sha256=verified,tests=variants)
(out/'HOST.json').write_text(json.dumps(report,indent=2))
print('HOST PASS',report['elapsed_host_s'],reference_seconds,info)
