"""Materialize guarded test inputs and independent CPU-oracle output for the sealed E8 packet."""
import numpy as np
from pathlib import Path
import sys,json,time,hashlib,shutil
begin=time.perf_counter()
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import projection as p
base=Path('/home/dmin/work/e8_nextgen_20261214/fixtures')
root=Path('/home/dmin/work/e8_release_20261214/fixtures')
root.mkdir(exist_ok=True)
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
for k,h in json.loads((here.parent/'pool/HOST.json').read_text())['sha256'].items():assert sha(base/k)==h
def dyads(region,n):
    # Integer WHT coefficients for 32 groups. 1²+...+32²+12²+8²+4²=108².
    # Rotate back with Pi/256. Even sums <=512 in magnitude are BF16-exact.
    rng=np.random.default_rng(2026121400+region)
    rows=[]
    for i in range(16*n):
        while True:
            groups=np.zeros((32,8),np.float32)
            axis=rng.integers(8,size=32)
            groups[np.arange(32),axis]=np.arange(1,33)*rng.choice([-1,1],size=32)
            groups[[29,30,31],(axis[29:]+1)%8]=[12,-8,4]
            pattern=groups.ravel()@p.pi.T
            if np.array_equal(pattern,p.o.bf16(pattern)):break
        rows.append(pattern*np.float32(2.**(i-32)))
    raw=np.array(rows,np.float32)
    assert np.array_equal(p.o.bf16(raw),raw)
    rot=p.o.rotate(raw)
    assert np.array_equal(rot,raw@p.pi)
    maxima=np.abs(rot.reshape(-1,32,8)).max(2)
    assert np.all(np.diff(maxima,axis=1)>0) and np.all(np.diff(maxima,axis=0)>0)
    return raw

cases={}
def setup(name,n,region,first,kind,scatter=False):
    start=time.perf_counter()
    f=root/name
    f.mkdir(exist_ok=True)
    for k in ('aux.bin','tables.bin','codebook_scaled_f32.bin'):
        shutil.copyfile(base/k,f/k)
    if kind=='dyad':raw=dyads(region,n)
    elif kind=='tie':
        raw=np.zeros((16,256),np.float32)
        raw[np.arange(16),np.arange(16)*13]=np.arange(1,17)
        assert np.all(np.ptp(abs(p.o.rotate(raw)).reshape(-1,8),axis=1)==0)
    elif kind=='zero': raw=np.zeros((16,256),np.float32)
    else:raw=p.raw[:16*n]
    assert np.array_equal(raw,p.o.bf16(raw))
    t=time.perf_counter()
    labels,sigma,y,winner=p.reference(raw)
    reference=time.perf_counter()-t
    if kind=='dyad':
        assert np.array_equal(sigma,108.*np.exp2(np.arange(n*16)-32))
        assert np.unique(labels.reshape(-1,32),axis=0).shape[0]==16*n
    if kind=='zero':assert np.all(sigma==1)
    if kind=='regular':
        for k,a,d in [('labels_u16',labels,np.uint16),('sigma_f32',sigma,np.float32),('reconstruction_f32',y,np.float32)]:
            assert a.astype(d).tobytes()==(base/(k+'.bin')).read_bytes()[:a.size*np.dtype(d).itemsize]
    slots=[8*((19+13*j)%32) for j in range(2*n)] if scatter else [first+j*8 for j in range(2*n)]
    assert len(set(slots))==len(slots) and all(0<=x<=248 and x%8==0 for x in slots)
    if not scatter:assert slots[0]//64==slots[-1]//64
    meta=np.full(12288//4,0x7FC0BEEF,dtype='<u4')
    meta[:2*n]=slots
    meta[16:19]=[region,int(scatter),n]
    meta.tofile(f/'metadata.bin')
    (raw.view('<u4')>>16).astype('<u2').tofile(f/'raw_bf16.bin')
    labels.astype('<u2').tofile(f/'labels_u16.bin')
    sigma.astype('<f4').tofile(f/'sigma_f32.bin')
    y.astype('<f4').tofile(f/'reconstruction_f32.bin')
    cache=bytearray([0x5a])*(8*4*4352)
    for i in range(n*16):
        slot=slots[i//8]+i%8
        packet=(region*4+slot//64)*4352
        a=packet+(slot%64)*64
        b=packet+4096+(slot%64)*4
        cache[a:a+64]=labels[32*i:32*i+32].astype('<u2').tobytes()
        cache[b:b+4]=sigma[i:i+1].astype('<f4').tobytes()
    (f/'expected_cache.bin').write_bytes(cache)
    cases[name]=dict(n=n,kind=kind,region=region,slots=slots,scatter=scatter,
                     oracle_s=reference,setup_s=time.perf_counter()-start,sha256={k.name:sha(k) for k in f.glob('*.bin')})
for i,(name,first) in enumerate([('first',0),('middle',128),('last',240),('edge',48),('next',64)]):
    setup(name,1,[7,1,4,0,6][i],first,'dyad')
setup('tie',1,5,96,'tie')
setup('zero',1,2,160,'zero')
setup('depth',2,3,80,'dyad')
setup('wrap',4,7,128,'dyad')
for n in (1,2,4):setup('regular'+str(n),n,3,64,'regular')
for n in (1,2,4,8):setup('scatter'+str(n),n,3,0,'regular',True)
setup('markers',4,6,0,'dyad',True)
setup('odd',3,4,0,'dyad',True)
report=dict(host_total_s=time.perf_counter()-begin,description='One independently addressed K/V plane-head per launch. 32 strictly increasing group maxima in each dyadic row, increasing row maxima. Separate tie and zero cases.',cases=cases)
(here/'FIXTURES.json').write_text(json.dumps(report,indent=2))
print('HOST PASS',len(cases),report['host_total_s'])
