"""Change only active run bases in the original scatter fixtures. Reuse CPU labels and scales."""
from run import HERE,WORK,sha,read,save
from pathlib import Path
import struct,shutil,time
records={}
start=time.perf_counter()
for n in (1,2,4,8):
    old='scatter'+str(n)
    name='contiguous'+str(n)
    source=WORK/'fixtures'/old
    dest=source.with_name(name)
    dest.mkdir(exist_ok=True)
    rec=read(HERE/'FIXTURES.json')['cases'][old]
    for k,h in rec['sha256'].items():
        assert sha(source/k)==h
        shutil.copyfile(source/k,dest/k)
    rec.update(slots=list(range(64,64+n*16,8)),oracle_reused_from=old,oracle_s=0)
    meta=bytearray((source/'metadata.bin').read_bytes())
    struct.pack_into('<'+'I'*2*n,meta,0,*rec['slots'])
    (dest/'metadata.bin').write_bytes(meta)
    cache=bytearray([90])*139264
    for j in range(2*n):
        offset=(rec['region']*4+1+j//8)*4352
        for file,width,sub in [('labels_u16.bin',512,0),('sigma_f32.bin',32,4096)]:
            data=(source/file).read_bytes()
            base=offset+sub+(j%8)*width
            cache[base:base+width]=data[j*width:(j+1)*width]
    if n<=4:assert cache==(source.with_name('regular'+str(n))/'expected_cache.bin').read_bytes()
    (dest/'expected_cache.bin').write_bytes(cache)
    rec.update(sha256={k.name:sha(k) for k in dest.glob('*.bin')})
    rec.pop('setup_s')
    records[name]=rec
save(HERE/'CONTROLS.json',dict(cases=records,host_total_s=time.perf_counter()-start))
