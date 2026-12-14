"""Host replay of the actual register operand lists and lane-specific Q/P byte ranges."""
from pathlib import Path
import re, json, hashlib, sys, time
import numpy as np
start=time.perf_counter()
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent.parent))
import projection as p
aux=(Path(json.loads((out.parent/'HOST.json').read_text())['fixture'])/'aux.bin').read_bytes()
assert hashlib.sha256(aux).hexdigest()==p.pack_aux()['sha256']
source=(out/'source/e8_projection.h').read_text()
ops=re.findall(r'R::(Interleave|DeInterleave)\((\w+),(\w+),(\w+),(\w+)\);',source)
assert sum(k=='Interleave' for k,*_ in ops)==12 and len(ops)==44
def shuffle(matrix,packing):
    regs={'a'+str(i):row for i,row in enumerate(matrix)}
    for k,d0,d1,s0,s1 in ops:
        if (k=='Interleave')!=packing:continue
        a,b=regs[s0],regs[s1]
        if packing: pair=np.stack((a,b),1).reshape(2,64)
        else: pair=np.stack((a,b)).reshape(64,2).T
        regs[d0],regs[d1]=pair
    return np.array([regs[('d' if packing else 'e')+str(i)] for i in range(len(matrix))])
def exchange(q,slot,w):
    l1=np.full(181248,0x5a,np.uint8)
    base=148096+16416*slot
    for lane,half in enumerate(np.split(q,2)):
        begin=base+8192*lane
        words=np.concatenate([shuffle(batch.T,True) for batch in np.split(half,4)])
        l1[begin:begin+8192]=words.ravel().view(np.uint8)
    assert (l1[:base]==0x5a).all() and (l1[base+16384:]==0x5a).all()
    recovered=l1[base:base+16384].view(np.float32).reshape(512,8)
    assert np.array_equal(recovered.view(np.uint32),q.view(np.uint32))
    landing=recovered@w.T
    result=[]
    for half in np.split(landing,2):
        for batch in np.split(half,4):
            result.append(shuffle(batch.reshape(16,64),False).T)
    returned=np.vstack(result)
    assert np.array_equal(returned,landing)
    return returned
tags=np.arange(4096,dtype=np.float32).reshape(512,8)
identity=np.vstack([np.eye(8),-np.eye(8)]).astype(np.float32)
for slot in (0,1):
    tagged=exchange(tags,slot,identity)
    assert np.array_equal(tagged,np.hstack([tags,-tags]))
    assert not np.array_equal(tagged,np.roll(tagged,256,axis=0))
q,s=p.o.normalize(p.raw@p.pi)
u,order,sg=p.canonical(q)
w=np.frombuffer(aux,'<f4',128).reshape(16,8)
sparse=np.frombuffer(aux,'<f4',8,1344).reshape(4,2)
bias=np.frombuffer(aux,'<f4',20,1152)
ids=np.frombuffer(aux,'<u4',20,1248)
dot=np.vstack([exchange(half,i%2,w) for i,half in enumerate(np.split(u,8))])
assert np.array_equal(w,p.p[p.project])
control=u@p.p[p.project].T
print('difference in individual host BLAS scores',np.max(np.abs(dot-control)),np.count_nonzero(dot!=control))
assert np.array_equal(dot,np.vstack([strip.copy(order="C")@p.p[p.project].T for strip in np.split(u,8)]))
score=np.empty((4096,20),np.float32)
for axis,k in re.findall(r'UpdateMicro<(\d+)>\(best,winner,e(\d+),bias,mask\);',source):
    assert ids[int(axis)]==p.project[int(k)]
    score[:,int(axis)]=dot[:,int(k)]
for axis,k in re.findall(r'DirectMicro<(\d+),(\d+)>\(best,winner,top0',source):
    assert ids[int(axis)]==p.special[int(k)]
    score[:,int(axis)]=(u[:,:2]*sparse[int(k)]).sum(1)
selected=ids[(score+bias).argmax(1)]
score[:,np.searchsorted(ids,p.project)]=control
control_winners=ids[(score+bias).argmax(1)]
assert np.array_equal(control_winners,selected)
labels=p.rank(p.restore(selected,order,sg))
assert np.array_equal(labels,p.get('labels_u16',np.uint16))
assert np.array_equal(selected,p.get('reference_channels_u32',np.uint32))
meta=json.loads((out/'isa-v1/isa.json').read_text())
log=(out/'build.log').read_text()
usage=np.array(re.findall(r'Total stack argument size: (\d+) bytes, Stack size: (\d+) bytes, VReg number: (\d+), MaskReg\(PReg\) number: (\d+)',log),int)
assert usage[:,:2].max()==0 and usage[:,2].max()<=32
report=dict(scope='host register and byte-layout replay, no modeled device semantics',slots=[0,1],lanes=[0,1],
            passed=True,swapped_lane_control='detected',padding='0x5A retained outside two active lane halves',
            labels=int(labels.size),label_mismatches=0,channel_mismatches=0,fp32_matmul='host NumPy',
            whole_matrix_vs_strip_numpy=dict(max_projected_dot_abs_delta=float(np.max(np.abs(dot-control))),
                nonidentical_values=int(np.count_nonzero(dot!=control)),winner_changes=0),
            per_batch=dict(interleave=12,deinterleave=32),elf_sha256=meta['so_sha256'],
            vf_maxima=dict(zip(['arg_bytes','stack_bytes','vreg','maskreg'],usage.max(0).tolist())),
            elapsed_host_seconds=time.perf_counter()-start)
(out/'LAYOUT.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
