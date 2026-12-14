"""Host-only compact scoring proxy + static proof for DIRECT. No kernel runs."""
from pathlib import Path
import numpy as np
import sys,hashlib,json,re
here=Path(__file__).parent
sys.path.insert(0,str(here.parent.parent))
import projection as p
src=here/'source'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
score=(src/'e8_score.h').read_text()
chan=np.array(re.findall(r'ScoreMicro<(\d+),(\d+)>',score),dtype=np.int32)
assert np.array_equal(chan[:,0],p.unique)
assert np.array_equal(chan[:,1],np.arange(20))
assert np.array_equal(p.get('tables',np.uint8)[131072:133120].view(np.float32).reshape(8,64).T,p.p)
report=dict(compact=chan[:,0].tolist(),aux=p.pack_aux(),all_labels=int(len(p.book)),builds={},cases={})
for variant,prefix,dirname in [('late','','source'),('early','EARLY_','source-early')]:
    folder=here/dirname
    receipt=json.loads((here/(prefix+'BUILD_RECEIPT.json')).read_text())
    assert receipt['status']=='STRICT_BUILD_PASS' and receipt['cleanup_confirmed']
    for f,h in receipt['source_files'].items():
        assert sha(folder/f)==h,f
        if variant=='early':
            assert (folder/f).read_bytes()==(b'#define EARLY_BOOT\n' if f.endswith('.cpp') else b'')+(src/f).read_bytes()
    log=here/(prefix.lower()+'build.log')
    assert sha(log)==receipt['log_sha256']
    frames=re.findall('Stack size: ([0-9]+) bytes',log.read_text())
    assert set(frames)=={'0'}
    isa=here/('isa-'+variant)
    summary=json.loads((isa/'isa.json').read_text())
    for name in ('cube','vec'):
        assert summary[name]['dis_sha256']==sha(isa/(name+'.dis'))
    cube=(isa/'cube.dis').read_text()
    assert cube.count('WAIT_FLAG_DEV.S')==1
    assert (cube.index('WAIT_FLAG_DEV.S')<cube.index('MOV_OUT_TO_L1'))==(variant=='early')
    assert cube.index('WAIT_FLAG_DEV.S')<cube.index('FIX_L0C_TO_UB.f32')
    assert cube.count('MMAD.bf162f32')==4*cube.count('FIX_L0C_TO_UB.f32')
    assert summary['vec']['ops']['SET_FLAG_V.MTE3']==summary['vec']['ops']['WAIT_FLAG.V.MTE3']
    report['builds'][variant]=dict(so_sha256=summary['so_sha256'],vec_sha256=summary['vec']['sha256'],zero_stack_records=len(frames),
        initial_mmad_before_boot=cube[:cube.index('WAIT_FLAG_DEV.S')].count('MMAD.bf162f32'))
assert report['builds']['early']['vec_sha256']==report['builds']['late']['vec_sha256']
rng=np.random.default_rng(202612115)
fresh=p.o.bf16(rng.normal(size=(67,256)).astype(np.float32)*np.exp2(np.arange(67)%17-8)[:,None].astype(np.float32))
fresh[:2]=0
fresh[1,31]=1
fresh[-4:,0]=65536
fresh[-4:,1]=-65536
stress=p.o.bf16(rng.normal(size=(5120,256)).astype(np.float32))
for name,x in [('regular',p.raw),('historical',p.old.fixtures()[0]),('fresh',fresh),('stress',stress)]:
    want=p.reference(x)
    q,sigma=p.o.normalize(x@p.pi)
    u,order,sign=p.canonical(q)
    proto=p.p[chan[:,0]]
    a=np.abs(u)
    plain=p.o.pair_sum(a[:,None,:]*proto[None,:,:])
    corr=a[:,7,None]*(np.float32(2)*proto[None,:,7])
    scores=np.where(sign.prod(-1)[:,None]<0,plain-corr,plain)+p.bias[chan[:,0]]
    win=chan[scores.argmax(1),0]
    points=p.restore(win,order,sign)
    labels=p.rank(points)
    assert np.array_equal(p.book[labels],points)
    y=p.o.bf16(p.scaled[labels].reshape(-1,256)*sigma[:,None])
    assert np.isfinite(y).all()
    # Host metrics only
    a,b=y.astype(float),want[2].astype(float)
    an,bn=np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1)
    cos=np.divide((a*b).sum(1),an*bn,out=((an==0)&(bn==0)).astype(float),where=(an*bn)>0)
    rel=np.linalg.norm(a-b,axis=1)/np.where(bn>0,bn,1)
    report['cases'][name]=dict(rows=len(x),mismatches=int((labels!=want[0]).sum()),
        max_rel=float(rel.max()),min_cos=float(cos.min()),bf16_steps=int(np.abs(p.o.ordered_bf16(y)-p.o.ordered_bf16(want[2])).max()),
        gate=bool(cos.min()>=.995 and rel.max()<=1/128 and np.all(an[bn==0]==0)))
report['scope']='Host proxy with x@Pi, FP32 normalization oracle, source-derived channel ids, pair score minus parity correction and exact rank. No target timing.'
(here/'audit_direct.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['cases'])
