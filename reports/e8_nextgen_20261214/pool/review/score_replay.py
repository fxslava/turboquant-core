"""Read-only replay of compact scoring and rank from frozen normalized rows and actual table ABI.
Run under WSL with the absolute path to the simulation fixture directory as argv[1].
"""
from pathlib import Path
import numpy as np
import sys,json,re,hashlib
fixtures=Path(sys.argv[1])
root=Path(__file__).resolve().parents[1]
def f(name,dtype):
    return np.fromfile(fixtures/(name+'.bin'),dtype)
x=f('normalized_f32','f4').reshape(-1,8)
k=np.argsort(-abs(x),axis=1,kind='stable')
a=np.take_along_axis(x,k,1)
p=np.prod(np.where(a<0,-1,1),axis=1)
a=abs(a)
u=f('aux','u4')
ids=u[312:332]
w=f('tables','f4')[32768:33280].reshape(8,64).T[ids]
b=u[288:308].view('f4')
s=(a[:,None,:]*w[None,:,:])
for _ in range(3):
    s=s[...,::2]+s[...,1::2]
score=np.where((p<0)[:,None],s[...,0]-2*w[None,:,7]*a[:,7,None],s[...,0])+b
direct=score.argmax(1)

# Execute the actual register interleave and de-interleave argument schedules on integer lane identities.
src=(root/'slot-03/source/e8_projection.h').read_text()
def transpose(rows,mode):
    reg={'a'+str(i):row for i,row in enumerate(rows)}
    pat='R::'+mode+r'\((\w+),(\w+),(\w+),(\w+)\);'
    for l,r,x,y in re.findall(pat,src):
        if mode=='Interleave':
            reg[l],reg[r]=np.column_stack([reg[x],reg[y]]).reshape(2,64)
        else:
            reg[l],reg[r]=np.concatenate([reg[x],reg[y]]).reshape(64,2).T
    last='d' if mode=='Interleave' else 'e'
    return np.stack([reg[last+str(i)] for i in range(len(rows))])
assert np.array_equal(transpose(np.arange(512).reshape(64,8).T,'Interleave').ravel(),np.arange(512))
assert np.array_equal(transpose(np.arange(1024).reshape(16,64),'DeInterleave').T.ravel(),np.arange(1024))
q=a.copy()
q[:,-1]*=p
dense=q@u[:128].view('f4').reshape(16,8).T
sparse=q[:,:2]@u[336:344].view('f4').reshape(4,2).T
columns=np.empty_like(score)
proj=re.findall(r'UpdateMicro<(\d+)>\(best,winner,e(\d+),bias,mask\)',src)
trivial=re.findall(r'DirectMicro<(\d+),(\d+)>\(best,winner,top0,top1,direct,bias,mask\)',src)
assert sorted(int(index) for index,_ in proj+trivial)==list(range(20))
for matrix,selection in [(dense,proj),(sparse,trivial)]:
    for index,col in selection:
        columns[:,int(index)]=matrix[:,int(col)]
projected=(columns+b).argmax(1)
def replay(win):
    q=u[128:288].view('i4').reshape(8,20).T[win]
    q[:,7]*=p
    q=np.take_along_axis(q,np.argsort(k),1)*np.where(x<0,-1,1)
    m=abs(q)
    key=(m//2)@(4**np.arange(8))
    nz=(m!=0)@(2**np.arange(8))
    sign=(q<0)@(2**np.arange(8))
    sign&=255-128*(m[:,0]%2)
    base=u[896+u[384+(key>>8)+256*(m[:,0]%2)]+(key&255)]
    left=u[3200+16*(nz&15)+(sign&15)]
    right=u[3200+(nz&240)+(sign>>4)]
    out=base+(left&15)+(right&15)*(left>>4)
    assert np.array_equal(out,f('labels_u16','u2'))
    assert np.array_equal(ids[win],f('reference_channels_u32','u4'))
    return dict(count=out.size,channel_mismatch=0,label_mismatch=0)
print(json.dumps(dict(direct=replay(direct),projection_np_fp32=replay(projected),pack_lane_order=True,select_lane_order=True,aux_sha256=hashlib.sha256((fixtures/'aux.bin').read_bytes()).hexdigest()),indent=2))
