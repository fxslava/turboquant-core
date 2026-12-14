"""Host proof on an unrolled FIFO abstraction with separate scalar issue and retire.
Acyclic tagged dependencies plus a path WAIT(g) -> SET(g+1) establish 1-safety.
The test does not model queue capacities, ISA lowering or visibility.
"""
from collections import defaultdict
from graphlib import TopologicalSorter, CycleError
import json
from pathlib import Path
from cpm import order


class Graph:
    def __init__(self):
        self.last = {}
        self.pred = {}
        self.events = defaultdict(lambda: [[], []])
        self.uses = defaultdict(list)

    def put(self, role, pipe, *after):
        node = len(self.pred)
        key = (role, pipe)
        self.pred[node] = set(after)
        if key in self.last:
            self.pred[node].add(self.last[key])
        self.last[key] = node
        return node

    def op(self, role, pipe):
        issue = self.put(role, 'S')
        return issue if pipe == 'S' else self.put(role, pipe, issue)

    def local(self, role, route, index, wait=False):
        assert 0 <= index <= 5
        node = self.op(role, route.split('_')[int(wait)])
        self.events[role, route, index][int(wait)].append((None,node))

    def mode(self, role, pipe, index, tag, wait=False):
        node = self.op(role, pipe)
        for leg in ([0,1] if role == 'C' else [role]):
            self.events['mode2', leg, index][int(wait)].append((tag,node))

    def check(self, n):
        prior = []
        matched = defaultdict(int)
        for key,(sets,waits) in self.events.items():
            assert len(sets) == len(waits), ('unbalanced',key)
            matched[str(key[0])] += len(sets)
            for i,((tag,s),(wanted,w)) in enumerate(zip(sets,waits)):
                assert tag == wanted, ('counter generation',key,tag,wanted)
                self.pred[w].add(s)
                if i:
                    prior.append((waits[i-1][1],s,key))
        # Never add reverse edges to enforce safety. Verify that they already follow.
        past = {}
        for node in TopologicalSorter(self.pred).static_order():
            bits = 0
            for parent in self.pred[node]:
                bits |= past[parent] | (1 << parent)
            past[node] = bits
        for w,s,key in prior:
            assert past[s] & (1 << w), ('possible second SET',key,w,s)
        checks = 0
        for key, chain in self.uses.items():
            for a,b in zip(chain,chain[1:]):
                assert past[b] & (1 << a), ('ownership',key,a,b)
                checks += 1
        for role in ['C',0,1] if n else []:
            end = self.last[role,'S']
            for (core,pipe),node in self.last.items():
                if core == role and pipe != 'S':
                    assert past[end] & (1 << node), ('unjoined',role,pipe)
        return dict(nodes=len(past), paired_per_leg_or_local=dict(matched),
                    wait_before_next_set=len(prior), ownership_edges=checks)


def check(n, defect=None):
    g = Graph()
    if not n:
        return g.check(n)
    slots = range(min(2,n))
    seq = order(n)
    def signal(route,i):
        g.local('C',route,i)
    def wait(route,i):
        g.local('C',route,i,True)
    def raw(i):
        s = i%2
        wait('MTE1_MTE2',s)
        g.uses['raw',s].append(g.op('C','MTE2'))
        signal('MTE2_MTE1',s)
    for s in slots:
        signal('MTE1_MTE2',s)
        for a in [s,4+s]:
            signal('M_MTE1',a)
            signal('FIX_M',a)
    for b in [2,3]:
        signal('M_MTE1',b)
    if defect == 'double prime':
        signal('M_MTE1',2)
    g.op('C','MTE2')  # Pi + weights before any raw DMA on this FIFO
    for i in slots:
        raw(i)
    for j,key in enumerate(seq):
        rot = key[0]=='R'
        i = int(key[1:])
        s = i%2
        a = s if rot else 4+s
        wait('M_MTE1',a)
        if rot:
            wait('MTE2_MTE1',s)
        else:
            g.mode('C','MTE1',2+s,i,True)
        load = g.op('C','MTE1')
        g.uses['A',a].append(load)
        if rot:
            g.uses['raw',s].append(load)
            signal('MTE1_MTE2',s)
            if i+2 < n:
                raw(i+2)
        else:
            for lane in [0,1]:
                g.uses['L1Q',lane,s,i] = [load]
            g.mode('C','MTE1',4+s,i+2)
        signal('MTE1_M',a)
        wait('FIX_M',a)
        wait('MTE1_M',a)
        for panel in range(4 if rot else 1):
            b = 2+(panel%2 if rot else s)
            wait('M_MTE1',b)
            g.uses['B',b].append(g.op('C','MTE1'))
            signal('MTE1_M',b)
            wait('MTE1_M',b)
            mm = g.op('C','M')
            g.uses['A',a].append(mm)
            g.uses['B',b].append(mm)
            g.uses['C',a].append(mm)
            signal('M_MTE1',b)
        signal('M_MTE1',a)
        signal('M_FIX',a)
        if j == 0:
            g.mode('C','S',8,0,True)
            for slot in slots:
                if not (defect == 'missing query prime' and slot == 0):
                    g.mode('C','MTE1',4+slot,slot)
        wait('M_FIX',a)
        if j:
            g.mode('C','FIX',10,seq[j-1],True)
        fix = g.op('C','FIX')
        g.uses['C',a].append(fix)
        for lane in [0,1]:
            g.uses['inbox',lane,j] = [fix]
        signal('FIX_M',a)
        g.mode('C','FIX',9,key)
    g.mode('C','FIX',10,seq[-1],True)
    for s in slots:
        wait('MTE1_MTE2',s)
        for a in [s,4+s]:
            wait('M_MTE1',a)
            wait('FIX_M',a)
    for b in [2,3]:
        wait('M_MTE1',b)
    signal('MTE1_M',0)
    wait('MTE1_M',0)
    for route in ['M_S','MTE2_S','FIX_S']:
        signal(route,5)
        wait(route,5)

    for lane in [0,1]:
        def local(route,index,consume=False):
            g.local(lane,route,index,consume)
        def vector(joins):
            for _ in range(joins):
                v = g.op(lane,'V')
                local('V_S',3)
                local('V_S',3,True)
                g.op(lane,'S')  # targeted UB visibility in scheduling wrapper
            return v
        g.op(lane,'MTE2')
        local('MTE2_V',2)
        for s in slots:
            for u in [s,2+s]:
                local('MTE3_V',u)
        g.mode(lane,'V',8,0)
        local('MTE2_V',2,True)
        for j,key in enumerate(seq):
            i = int(key[1:])
            s = i%2
            rot = key[0]=='R'
            g.mode(lane,'S',9,key,True)
            if defect == 'early landing return' and j == 0:
                g.mode(lane,'V',10,key)
            read = vector(1 if rot else 4)
            chain = g.uses['inbox',lane,j]
            chain.append(read)
            if j+1 < len(seq):
                chain.append(g.uses['inbox',lane,j+1][0])
            if not (defect == 'early landing return' and j == 0):
                g.mode(lane,'V',10,key)
            if rot:
                vector(3)
                local('MTE3_V',s,True)
                local('MTE3_V',2+s,True)
                prep = vector(5)
                for target in ['perm','out','pack']:
                    g.uses[target,lane,s].append(prep)
                g.mode(lane,'S',4+s,i,True)
                local('V_MTE3',2+s)
                local('V_MTE3',2+s,True)
                send = g.op(lane,'MTE3')
                g.uses['pack',lane,s].append(send)
                g.uses['L1Q',lane,s,i].insert(0,send)
                if i>=2:
                    g.uses['L1Q',lane,s,i-2].append(send)
                local('MTE3_V',2+s)
                g.mode(lane,'MTE3',2+s,i)
            else:
                code = vector(8)
                for target in ['perm','out']:
                    g.uses[target,lane,s].append(code)
                local('V_MTE3',s)
                local('V_MTE3',s,True)
                g.op(lane,'MTE3')
                g.uses['out',lane,s].append(g.op(lane,'MTE3'))
                local('MTE3_V',s)
        for s in slots:
            g.mode(lane,'S',4+s,max(range(s,n,2))+2,True)
            for u in [s,2+s]:
                local('MTE3_V',u,True)
        for route in ['V_S','MTE3_S']:
            local(route,5)
            local(route,5,True)
    return g.check(n)


if __name__ == '__main__':
    report = {n:check(n) for n in range(9)}
    negative = {}
    for case in ['double prime','missing query prime','early landing return']:
        try:
            check(4,case)
        except (AssertionError,CycleError) as e:
            negative[case] = str(e.args[0])
        else:
            raise RuntimeError(case)
    out = dict(scope='host tagged event DAG, unbounded queues', positive=report, rejected=negative)
    print(report[8],negative)
    (Path(__file__).parent/'schedule.json').write_text(json.dumps(out,indent=2)+'\n')
