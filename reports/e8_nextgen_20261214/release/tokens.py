"""Manual schedule expansion using the reviewed direct_graph and original marked-graph checker."""
from pathlib import Path
import sys, json
if len(sys.argv)==1 and sys.platform.startswith("linux"):
    sys.argv.append("/mnt/c/PipeSim/profiles/ascend950pr.json")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_schedule import Graph

def replay(n,variant="sorted",fault=None):
    early=False
    final=0 if variant in ("balanced","drain","sorted") else 5
    g=Graph()
    if not n:
        return g.check(n)
    c='C'
    def op(pipe):
        return g.op(c,pipe)
    def sig(route,k):
        g.local(c,route,k)
    def wait(route,k):
        g.local(c,route,k,True)
    def raw(i):
        assert i<n
        s=i%2
        wait('MTE1_MTE2',s)
        g.uses['raw',s].append(op('MTE2'))
        sig('MTE2_MTE1',s)
    def prime(s):
        for r in ['MTE1_MTE2','M_MTE1','FIX_M']:
            sig(r,s)
    def rotate(i):
        s=i%2
        wait('M_MTE1',s)
        wait('MTE2_MTE1',s)
        read=op('MTE1')
        g.uses['raw',s].append(read)
        g.uses['A',s].append(read)
        sig('MTE1_MTE2',s)
        sig('MTE1_M',s)
        wait('FIX_M',s)
        wait('MTE1_M',s)
        for p in (0,1,~0,2,~1,3,~2,~3):
            load=p>=0
            b=2+(p if load else ~p)%2
            if load:
                wait('M_MTE1',b)
                m=op('MTE1')
                g.uses['pi',p].append(m)
                sig('MTE1_M',b)
            else:
                wait('MTE1_M',b)
                m=op('M')
                g.uses['A',s].append(m)
                g.uses['C',s].append(m)
                sig('M_MTE1',b)
            g.uses['B',b].append(m)
        sig('M_MTE1',s)
        sig('M_FIX',s)
    def fix(i):
        s=i%2
        wait('M_FIX',s)
        if i and fault!="missing FREE":
            g.mode(c,'FIX',10,i-1,True)
        x=op('FIX')
        g.uses['C',s].append(x)
        for a in range(2):
            g.uses['in',a,i]=[x]
        sig('FIX_M',s)
        g.mode(c,'FIX',9,i)
    def phase(i):
        rotate(i)
        raw(i+2)
        fix(i)
    if early:
        g.mode(c,'S',8,0,True)
    for p in range(4):
        g.uses['pi',p].append(op('MTE2'))
    prime(0)
    if fault!='missing prime':
        sig('MTE1_M' if fault=='wrong route' else 'M_MTE1',2)
    if fault=='duplicate SET':sig('M_MTE1',2)
    sig('M_MTE1',3)
    raw(0)
    if n>1:
        prime(1)
        raw(1)
    rotate(0)
    if not early:
        g.mode(c,'S',8,0,True)
    fix(0)
    if n>1:
        if n>2:
            raw(2)
        i=1
        while i+3<n:
            phase(i)
            phase(i+1)
            i+=2
        if n%2:
            rotate(i)
            fix(i)
            rotate(i+1)
            fix(i+1)
        else:
            if i+2<n:
                phase(i)
                rotate(i+1)
                fix(i+1)
                i+=2
            rotate(i)
            fix(i)
    g.mode(c,'FIX',10,n-1,True)
    slots=range(min(n,2))
    for s in slots:
        for route in ['MTE1_MTE2','M_MTE1','FIX_M']:
            wait(route,s)
    if fault=='reprime before drain':
        sig('M_MTE1',2)
        wait('M_MTE1',2)
    wait('M_MTE1',2)
    wait('M_MTE1',3)
    for route,k in [('MTE1_M',0),('M_S',final),('MTE2_S',final),('FIX_S',final)]:
        sig(route,k)
        wait(route,k)
    for a in range(2):
        def event(r,k):
            g.local(a,r,k)
            g.local(a,r,k,True)
        def join():
            event('V_S',3)
            g.op(a,'S')
        def consume(i):
            s=i%2
            g.mode(a,'S',9,i,True)
            if fault=='early FREE':g.mode(a,'V',10,i)
            snapshot=g.op(a,'V')
            g.uses['in',a,i].append(snapshot)
            if i+1<n:
                g.uses['in',a,i].append(g.uses['in',a,i+1][0])
            join()
            if fault!='early FREE':g.mode(a,'V',10,i)
            if variant=='cluster':
                for batch in [1,1,32]:
                    for _ in range(batch):
                        g.op(a,'V')
                    join()
            g.local(a,'MTE3_V',s,True)
            g.uses['output',a,s].append(g.op(a,'V'))
            if variant=='cluster':
                g.op(a,'V')
            join()
            for vf in range({'norm':16,'cluster':4,'combined':4,'balanced':12,'drain':16,'sorted':16}[variant]):
                g.uses['output',a,s].append(g.op(a,'V'))
                join()
            event('V_MTE3',s)
            if fault=='early store credit':g.local(a,'MTE3_V',s)
            for _ in range(2):
                g.uses['output',a,s].append(g.op(a,'MTE3'))
            if fault!='early store credit':g.local(a,'MTE3_V',s)
        g.op(a,'MTE2')
        g.op(a,'MTE2')
        g.local(a,'MTE2_V',2)
        for s in slots:
            g.local(a,'MTE3_V',s)
        g.mode(a,'V',8,0)
        g.local(a,'MTE2_V',2,True)
        consume(0)
        if n>1:
            i=1
            while i+2<n:
                consume(i)
                consume(i+1)
                i+=2
            consume(i)
            if n%2:
                consume(i+1)
        for s in slots:
            g.local(a,'MTE3_V',s,True)
        event('MTE3_S',final)
        event('V_S',final)
    return g.check(n)


if __name__=='__main__':
    data={'geometry':'1 AIC + 2 AIV, depth 2, single landing, N=0..8', 'runs':[replay(n) for n in range(9)],'rejections':{}}
    for fault in ['wrong route','duplicate SET','missing prime','reprime before drain','early FREE','early store credit','missing FREE']:
        try: replay(4,fault=fault)
        except AssertionError as e:data['rejections'][fault]=str(e)
        else: raise RuntimeError(fault)
    print(data['rejections'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(data,indent=2))
