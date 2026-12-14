"""Read FULLLOG as root in WSL. No inference of engine execution start from dispatch."""
from attribute import tr,here
import re,json,sys
from collections import Counter,defaultdict
from pathlib import Path
from itertools import combinations
select={'SET_FLAG','WAIT_FLAG','WAIT_FLAG_DEV','SET_CROSS_CORE','LOAD_2Dv2','MMAD','FIX_L0C_TO_DST','VF','DSB','END','MOV_SRC_TO_DST_ALIGNv2','DCCI'}
def read(path):
    c=Counter()
    r=[]
    for line in path.open():
        fields=line.split(None,11)
        if len(fields)<11 or fields[2]!='(PC:':continue
        op=fields[10]
        c[fields[4]+' '+op]+=1
        if op in select:
            t,pc,p,b,i,o,x=tr.ROW.search(line).groups()
            assert op==o
            r.append(tr.Record(int(t),int(pc,16),p,b.strip(),int(i),o,x))
    return c,sorted(r,key=lambda r:r.tick)
def role(d,name):
    f=lambda suffix:d/('core0.'+name+'.'+suffix+'.dump')
    pop,p=read(f('instr_popped_log'))
    ret,t=read(f('instr_log'))
    issued,execs=Counter(),Counter()
    for line in f('ccu_log').open():
        if ' INSTR] instr.name=' not in line:continue
        m=tr.CCU.search(line)
        if m:
            _,typ,op,pc,i=m.groups()
            (issued if typ=='ISSUE' else execs)[int(pc,16),int(i),op]+=1
    stamps={x.key:x.tick for x in p}
    def flags(rows):
        table=defaultdict(list)
        for x in rows:
            if x.opcode in ('SET_FLAG','WAIT_FLAG'):
                src,dst,k,v=tr.FLAG.match(x.operands).groups()
                assert int(v)==0 and int(k,0)<=3
                table[f'{src}-{dst}-{int(k,0)}',x.opcode].append(x)
        return table
    a,b=flags(p),flags(t)
    assert a.keys()==b.keys()
    local={}
    for route in sorted(set(k for k,o in b)):
        s,w=b[route,'SET_FLAG'],b[route,'WAIT_FLAG']
        assert len(s)==len(w)>0
        for op in ('SET_FLAG','WAIT_FLAG'):
            assert Counter(x.key for x in a[route,op])==Counter(x.key for x in b[route,op])
        local[route]=[]
        for j,(u,v) in enumerate(zip(s,w)):
            assert (not j or w[j-1].tick<=u.tick) and u.tick<=v.tick,(route,j,u,v)
            local[route].append([j,stamps[u.key],u.tick,stamps[v.key],v.tick])
    def ticks(rows,op,val):
        return [r.tick for r in rows if r.opcode==op and int(re.search(r'=0x(\w+)',r.operands)[1],16)==val]
    cross={}
    for op,k in [('SET_CROSS_CORE',0x821),('SET_CROSS_CORE',0x921),('SET_CROSS_CORE',0xa21),('WAIT_FLAG_DEV',8),('WAIT_FLAG_DEV',9),('WAIT_FLAG_DEV',10)]:
        cross[hex(k)]=[ticks(rows,op,k) for rows in (p,t)]
    assert sum(len(y) for v in cross.values() for y in v)==sum(r.opcode in ('WAIT_FLAG_DEV','SET_CROSS_CORE') for r in p+t)
    spans=defaultdict(list)
    for x in t:
        if x.opcode in ('MMAD','FIX_L0C_TO_DST','LOAD_2Dv2','VF') or (x.pipe=='MTE3' and 'Dst:OUT' in x.operands):
            assert stamps[x.key]<=x.tick
            spans[x.pipe].append([stamps[x.key],x.tick])
    ends=[x.tick for x in t if x.opcode=='END']
    assert len(ends)==1 and max(a[-1][-1] for a in local.values())<=ends[0]
    return dict(issue_attempts=sum(issued.values()),issue_unique=Counter(x[-1] for x in issued),execute_unique=Counter(x[-1] for x in execs),
                popped=pop,retired=ret,local=local,cross=cross,spans=spans,end=ends[0],dsb=[x.tick for x in t if x.opcode=='DSB'],
                dma=[x.operands for x in t if x.pipe=='MTE3' and 'Dst:OUT' in x.operands])
def analyze(file):
    m=json.loads(file.read_text())
    assert m['status']=='PASS'
    n=m['n']
    c,*lanes=[role(Path(m['native']),name) for name in ('cubecore0','veccore0','veccore1')]
    boot,=c['cross']['0x8'][1]
    ready=c['cross']['0x921'][1]
    free=c['cross']['0xa'][1]
    load,mm,fix=[c['spans'][k] for k in ('MTE1','CUBE','FIXP')]
    assert len(ready)==len(free)==len(fix)==n and len(load)==5*n and len(mm)==4*n
    assert boot<=fix[0][1]
    for j in range(n):
        assert mm[4*j+3][1]<=fix[j][1]<=ready[j]<=free[j]<=c['end']
        if j:assert free[j-1]<=fix[j][1]
    for lane in lanes:
        send,=lane['cross']['0x821'][0]
        assert send<=boot
        take=lane['cross']['0x9'][1]
        give=lane['cross']['0xa21'][0]
        vf,out=lane['spans']['PUSHQ'],lane['spans']['MTE3']
        dsb=lane['dsb']
        assert len(vf)==len(dsb)==18*n and len(take)==len(give)==n and len(out)==2*n
        for j in range(n):
            assert ready[j]<=take[j]<=vf[18*j][0]<=vf[18*j][1]<=dsb[18*j]<=give[j]<=free[j],(j,ready,take,vf[18*j],dsb[18*j],give,free)
            gate=lane['local'][f'VEC-MTE3-{j%2}'][j//2]
            back=lane['local'][f'MTE3-VEC-{j%2}'][j//2+1]
            assert dsb[18*j+17]<=gate[2]<=gate[4]<=out[j*2][1]<=out[j*2+1][1]<=back[2]<=lane['end']
            for i in [2*j,2*j+1]:
                dest,src=re.search(r'XD:X\d+=(0x\w+), XN:X\d+=(0x\w+)',lane['dma'][i]).groups()
                assert int(dest,16)%32==int(src,16)%32==0
        for j,z in enumerate(dsb):
            join=lane['local']['VEC-SCALAR-3'][j]
            assert vf[j][1]<=join[2]<=join[4]<=z
    overlap={}
    if n==8:
        lo,hi=fix[1][1],fix[6][1]
        sets={k:set().union(*(range(max(a,lo),min(b,hi)) for a,b in c['spans'][k])) for k in ['MTE1','CUBE','FIXP']}
        for size in (2,3):
            for keys in combinations(sets,size):
                overlap['+'.join(keys)]=len(set.intersection(*(sets[k] for k in keys)))
        overlap['window']=[lo,hi]
    return dict(name=m['name'],n=n,case=m.get('case','archive'),block=0,receipt=str(file),aic=c,aiv=lanes,inflight_only=overlap)
if __name__=='__main__':
    dest=here/'full_log'
    dest.mkdir(exist_ok=True)
    for path in [here.parent/'polish',here]:
        for file in sorted((path/'results').glob('*/*-trace-*/RESULT.json')):
            if file.parent.parent.name not in ('sorted','scatter'):continue
            if len(sys.argv)>1 and sys.argv[1] not in str(file):continue
            print(file.parent.name,flush=True)
            data=analyze(file)
            (dest/(file.parent.name+'.json')).write_text(json.dumps(data,indent=1)+'\n')
