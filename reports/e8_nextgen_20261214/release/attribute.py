"""Read the same-ELF CAModel instruction dumps in WSL. Run as root for read-only logs."""
import json,re,sys,hashlib
from collections import Counter
from statistics import mean
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'e8_pipeline_evolution_20261210/wave5/analysis'))
import trace_timeline as tr
tokens='SnapshotVF NormalizeSum NormalizeScale NormalizeDivide NormalizeSchedule SigmaPackVF QuerySoAVF CanonicalVF MipsVF RestoreVF RestoreLookupVF LookupVF EncodeScheduleVF'.split()

def fast_rows(path,need):
    with path.open() as stream:
        for line in stream:
            if not need.search(line):continue
            match=tr.ROW.search(line)
            if match:
                tick,pc,pipe,binary,identity,opcode,operands=match.groups()
                yield tr.Record(int(tick),int(pc,16),pipe,binary.strip(),int(identity),opcode,operands)

def records(d,role):
    f=d/f'core0.{role}.instr_log.dump'
    pop=d/f'core0.{role}.instr_popped_log.dump'
    base=next(r.pc for r in tr.rows(pop) if r.opcode=='MOV_XD_SPR' and 'SPR:PARA_BASE' in r.operands)
    waits={r.key:r.tick for r in fast_rows(pop,re.compile('WAIT_FLAG_DEV'))}
    records={r.key:r for r in fast_rows(f,re.compile('WAIT_FLAG_DEV|SET_FLAG_DEV|MMAD|FIX_L0C|MTE3 | VF |RV_VSTI|RV_VSCATTER'))}
    retired=sorted(records.values(),key=lambda x:x.tick)
    delays=[dict(id=int(re.search(r'=0x(\w+)',r.operands)[1],16),pop=waits[r.key],retire=r.tick,span=r.tick-waits[r.key]) for r in retired if r.opcode=='WAIT_FLAG_DEV']
    return base,retired,delays

def analyze(name,n):
    run,=[f for f in (here/'results'/name).glob(f'{name}-n{n}-trace-*/RESULT.json') if json.loads(f.read_text())['status']=='PASS']
    meta=json.loads(run.read_text())
    d=Path(meta['native'])
    idir=here/meta['slot']/('isa-'+name)
    isa=tr.Isa(idir/'vec.dis')
    manifest=json.loads((idir/'isa.json').read_text())
    assert meta['elf'] in json.dumps(manifest)
    aicbase,aic,waits=records(d,'cubecore0')
    cube=tr.Isa(idir/'cube.dis')
    def inst(r):return cube.instructions.get(r.pc-aicbase,('',''))[0]
    mm=[(r.tick,r.operands.split()[0]) for r in aic if r.opcode.startswith('MMAD')]
    fix=[r.tick for r in aic if inst(r).startswith('FIX_L0C_TO_UB')]
    boot=[r.tick for r in aic if inst(r).startswith('WAIT_FLAG_DEV.S')]
    events=[(r.tick,inst(r),r.operands) for r in aic if inst(r).startswith(('WAIT_FLAG_DEV','SET_FLAG_DEV'))]
    print(name,len(mm),len(fix),boot,Counter(inst(r) for r in aic if r.pipe in ('FIX','FIXP')))
    assert len(mm)==4*n and len(fix)==1*n
    assert len(boot)==1
    fix_r=[r.tick for r in aic if 'Src:L0C32, Dst:UB' in r.operands and '0x10000101000' in r.operands]
    fix_p=[t for t in fix if t not in fix_r]
    assert len(fix_r)==n
    result=dict(name=name,n=n,active=meta['active'],total=meta['total'],elf=meta['elf'],native=str(d),
                cube=dict(mmad=mm,fix=fix,boot=boot,events=events,waits=waits,rotation=fix_r,projection=fix_p),lanes=[])
    samples=[]
    for lane in (0,1):
        base,rows,waits=records(d,'veccore'+str(lane))
        out=[r.tick for r in rows if r.pipe=='MTE3' and 'Src:UB, Dst:OUT' in r.operands]
        q=[(r.tick,r.operands) for r in rows if r.pipe=='MTE3' and r.opcode.startswith('MOV') and 'Dst:OUT' not in r.operands and r.opcode!='MOV_SPR_XN']
        assert len(out)==2*n, out
        vf=[]
        pieces={}
        stores=[r for r in rows if r.opcode in ('RV_VSTI','RV_VSCATTER')]
        for r in rows:
            if r.opcode!='VF':continue
            _,_,target,symbol=tr.stage(r,isa,base)
            key=next((k for k in tokens if k in symbol),None)
            assert key,(hex(target),symbol)
            duration=int(tr.VF_ELAPSED.search(r.operands)[1])
            vf.append((r.tick,key,duration))
            if key=='EncodeScheduleVF':
                # Attribute elapsed portions to completed permutation, winner, coordinates and label.
                # These are retirement markers within one VF, not isolated stage costs.
                start=r.tick-duration
                hits=[(x.pc-base-target,x.tick,x.opcode) for x in stores if start<=x.tick<=r.tick and target<=x.pc-base<target+0x1600]
                writes=sorted((pc,t) for pc,t,op in hits if op=='RV_VSTI')
                scatter=[t for pc,t,op in hits if op=='RV_VSCATTER']
                assert len(writes)==10 and len(scatter)==8,(hex(target),hits)
                bounds=[start,max(t for pc,t in writes[:8]),writes[8][1],max(scatter),r.tick]
                assert bounds==sorted(bounds)
                pieces[r.tick]=dict(zip(['CanonicalVF','MipsVF','RestoreVF','LookupVF'],[b-a for a,b in zip(bounds,bounds[1:])]))
                assert sum(pieces[r.tick].values())==duration
            elif key=='RestoreLookupVF':
                start=r.tick-duration
                coords=[x.tick for x in stores if x.opcode=='RV_VSCATTER' and start<=x.tick<=r.tick and target<=x.pc-base<target+0x800]
                assert len(coords)==8
                pieces[r.tick]=dict(RestoreVF=max(coords)-start,LookupVF=r.tick-max(coords))
        end=[i for i,(_,k,_) in enumerate(vf) if k in ('LookupVF','RestoreLookupVF','EncodeScheduleVF')][3::4]
        assert len(end)==n and end[-1]==len(vf)-1
        assert len(q)==len(fix_p)
        assert len([w for w in waits if w['id']==9])==len(fix)
        data=dict(vf=vf,labels=out[::2],sigma=out[1::2],q=q,intervals=[],waits=waits,within_vf=pieces)
        for i in range(1,n):
            interval=vf[end[i]][0]-vf[end[i-1]][0]
            stats=Counter()
            for tick,k,duration in vf[end[i-1]+1:end[i]+1]:
                if tick in pieces:stats.update(pieces[tick])
                else:stats[k]+=duration
            stats['outside']=interval-sum(stats.values())
            stats['interval']=interval
            data['intervals'].append(stats)
            if 2<=i<=6:samples.append(stats)
        result['lanes'].append(data)
    paired=list(map(max,zip(*(lane['labels'] for lane in result['lanes']))))
    result['paired_labels']=paired
    result['interior_label_delta']=[paired[i]-paired[i-1] for i in range(2,n-1)]
    if samples:
        result['mean_vf']={k:mean(s[k] for s in samples) for k in sorted(set().union(*samples))}
        print(result['mean_vf'],result['interior_label_delta'])
    (here/f'{name}-n{n}-analysis.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':analyze(sys.argv[1],int(sys.argv[2]))
