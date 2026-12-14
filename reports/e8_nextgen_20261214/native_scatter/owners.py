"""Host-only placement experiment with frozen device values. No quantization or device simulation."""
from pathlib import Path
import random
from collections import Counter
cases=Path(__file__).resolve().parent.parent/'golden_gate/slot-06'
root,=cases.glob('golden-sorted-8-*')
raw=[(root/f'actual_{name}.bin').read_bytes() for name in ['labels_u16','sigma_f32']]
H=4
pages=8
capacity=pages*64
plane=H*pages*4352
rng=random.Random(3510)
prior=rng.randbytes(plane*2+256)
def check(slots,initial):
    valid={s:t for t,s in enumerate(slots) if 0<=s<capacity}
    if len(valid)!=sum(0<=s<capacity for s in slots):raise ValueError('duplicate destination')
    # Give each plane/head a distinct deterministic permutation of real payload rows.
    def payload(t,p,h):
        i=(t+17*h+59*p)%128
        return raw[0][i*64:(i+1)*64],raw[1][i*4:(i+1)*4]
    target=bytearray(initial)
    oracle=bytearray(initial)
    owners={}
    dma,beat,distinct=0,0,set()
    for block in range(H):
        for lane in (0,1):
            for start in range(0,len(slots),8):
                prev=-1
                beats=set()
                for t in range(start,min(start+8,len(slots))):
                    s=slots[t]
                    if s<0 or s>=capacity:
                        prev=-1
                        continue
                    packet=128+lane*plane+(s//64*H+block)*4352
                    label=packet+s%64*64
                    sigma=packet+4096+s%64*4
                    assert label%32==sigma%4==0
                    dma+=int(label!=prev)
                    prev=label+64
                    beats.add(sigma//32)
                    for off,data in zip((label,sigma),payload(t,lane,block)):
                        assert owners.setdefault(off//128,(block,lane))==(block,lane)
                        target[off:off+len(data)]=data
                        distinct.add(off)
                beat+=len(beats)
    # Construct expected packets in physical order without using the writer offsets.
    cursor=128
    for p in (0,1):
        for page in range(pages):
            for h in range(H):
                for part,width in enumerate((64,4)):
                    for r in range(64):
                        t=valid.get(64*page+r)
                        if t is not None:oracle[cursor:cursor+width]=payload(t,p,h)[part]
                        cursor+=width
    assert cursor==len(oracle)-128 and target==oracle and len(distinct)==len(valid)*H*4
    return bytes(target),(len(valid)*8,((len(slots)+7)//8)*64,dma,beat)
print('Host only. K/V paired by head. Columns are useful rows, scheduled rows, label runs, sigma beats per VF summed.')
for n in (1,2,4,8):
    size=n*8
    for kind,slots in [('dense',list(range(size))),('boundary',list(range(61,61+size))),('random',rng.sample(range(capacity),size)),('holes',[(-1 if i%5==0 else capacity if i%7==0 else 3*i) for i in range(size)])]:
        image,count=check(slots,prior)
        check(slots[::-1],image)
        print(n,kind,*count)
for distance in (1,7,8,16,32):
    try:check([7]+[-1]*(distance-1)+[7],prior)
    except ValueError:continue
    raise AssertionError('duplicate accepted')
print('PASS 16 maps + 16 repeated writes, full bytes, ownership and duplicate rejection')
