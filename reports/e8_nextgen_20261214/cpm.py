"""Max-plus research model. Outputs analytical cycles, never CAModel or silicon timing."""
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
W = HERE.parent/'e8_pipeline_evolution_20261210'/'wave6'
arch = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('C:/PipeSim/profiles/ascend950pr.json')
p = json.loads(arch.read_text())
ch = p['transfer_channels']
c = p['compute_engines']['cube']
v = p['compute_engines']['vector']
handoff = p['synchronization']['sync_handoff_cycles']
dispatch = int(p['compute_engines']['scalar']['pipeline_latency_cycles'])
vlaunch = int(v['pipeline_latency_cycles'] + v['issue_overhead_cycles'])
assert v['register_bytes'] == 256 and p['memory_domains']['UB']['size_bytes'] == 221184
# Explicit sensitivity budgets in 256 B register operations, VF groups, directed joins.
# Per AIV, per strip. These are instructions to budget, not generated ISA counts.
work = {
    'snapshot': (32*2, 1, 1),
    'norm': (128*4 + 8*12 + 96 + 32*40, 10, 3),
    'prep': (32*8 + 4*(28*9+64) + 32*4, 2+4, 1+4),
    'select': (4*(16*8 + 4*8 + 24), 4, 4),
    'codec': (4*(8*20 + 8*10 + 48), 8, 8),
    'simd20': (4*20*28, 4, 4)
}


def transfer(route, size):
    a = ch[route]
    return int(a['base_latency_cycles']) + ceil(max(size, a['min_burst_bytes']) / a['bandwidth_bytes_per_cycle'])


def mm(m, k, n, dtype):
    return int(c['pipeline_latency_cycles']+c['issue_overhead_cycles']) + ceil(m*k*n / c['dtype_profiles'][dtype]['macs_per_cycle'])


def layout(items, align):
    address = 0
    views = {}
    for name, size, count in items:
        assert size % 32 == address % 32 == 0
        step = size + 32
        assert step % 256
        views[name] = dict(base=address, bytes=size, count=count, stride=step,
                           groups=[((address+i*step)//32) % 8 for i in range(count)])
        address += count * step
    return views, ceil((address+align)/512)*512


ub, dynamic = layout([('inbox',16384,1), ('rotation',8192,2), ('soa',8192,1), ('query',8192,2),
                      ('permutation',8192,2), ('top2',2048,2), ('output',544,2), ('norm',256,1),
                      ('reciprocal',256,1), ('status',256,1), ('channel',1024,1),
                      ('coordinates',2048,1), ('tables',13312,1)], 256)
l1, cbuf = layout([('pi',131072,1), ('projection',512,1), ('raw',8192,2), ('query',16384,2)], 0)
assert dynamic == 97280 and cbuf == 181248
assert dynamic + 8192 + 32768 <= 262144
assert (16384+32768 <= 65536 and 2*32768 <= 65536 and 32768+65536 <= 262144)


def order(n):
    if not n:
        return []
    if n == 1:
        return ['R0','P0']
    sequence = ['R0','R1']
    base = 0
    while base+3 < n:
        sequence.extend([f'P{base}',f'R{base+2}',f'P{base+1}',f'R{base+3}'])
        base += 2
    if n % 2:
        sequence.extend([f'P{base}',f'R{base+2}',f'P{base+1}',f'P{base+2}'])
    else:
        sequence.extend([f'P{base}',f'P{base+1}'])
    return sequence


class Graph:
    def __init__(self):
        self.events = {}
        self.last = {}
        self.busy = defaultdict(int)

    def put(self, name, pipe, duration, *deps):
        assert name not in self.events
        if pipe in self.last:
            deps = deps + ((self.last[pipe], 0),)
        ready = [(self.events[key]['end']+cost, key) for key, cost in deps if key]
        start, parent = max(ready, default=(0, None))
        self.events[name] = dict(pipe=pipe, start=start, end=start+duration, parent=parent)
        if pipe:
            self.last[pipe] = name
            self.busy[pipe] += duration
        return name

    def end(self, name):
        return self.events[name]['end'] if name else 0


def sim(n, *, vector_cost=1, reverse=214, delay=0, extra_skew=0, control=False,
        early_out_wait=False, detail=False):
    if not n:
        return {'cycles':0}
    g = Graph()
    d = handoff
    def vf(kind, lane, name, *deps):
        count, calls, joins = work[kind]
        if control and kind == 'prep':
            count -= 32*4
        cost = ceil(count*vector_cost) + calls*(vlaunch+dispatch) + joins*d
        if kind == 'prep' and lane == 1:
            cost += extra_skew
        return g.put(kind+name+str(lane), f'V{lane}', cost, *deps)
    start = g.put('guard', 'S', dispatch)
    init = g.put('boot', None, d+delay, (start,0))
    for j in range(4):
        pi = g.put('pi'+str(j), 'MTE2', transfer('MTE2',32768), (start,0))
    if not control:
        g.put('weight', 'MTE2',transfer('MTE2',512))
    tables = [g.put(f'tables{l}', f'input{l}', transfer('MTE2_UB',13312), (start,0)) for l in range(2)]
    free_b = [None,None]
    free_a, free_c, free_l1, free_q, pack = {}, {}, {}, {}, {}
    landing = init
    q_ready = {}
    raw = {}
    waits, stalls = [], []
    def load(i):
        s = i%2
        raw[i] = g.put(f'x{i}','MTE2',transfer('MTE2',8192),(free_l1.get(s),d))
    for i in range(min(n,2)):
        load(i)
    for name in (order(n) if not control else [f'R{i}' for i in range(n)]):
        i = int(name[1:])
        s = i%2
        rot = name[0]=='R'
        key = (name[0],s)
        deps = [(free_a.get(key),d)]
        if rot:
            deps.append((raw[i],d))
        else:
            deps.extend((t,d) for t in q_ready[i])
        a = g.put('a'+name,'MTE1',transfer('MTE1',8192 if rot else 16384),*deps)
        if rot:
            free_l1[s] = a
            if i+2 < n:
                load(i+2)
        else:
            free_q[s] = a
        for j in range(4 if rot else 1):
            bslot = j%2 if rot else s
            b = g.put(f'b{name}.{j}', 'MTE1', transfer('MTE1',32768 if rot else 512),
                      (free_b[bslot],d))
            cost = mm(16,256,64,'bf16') if rot else mm(512,8,16,'fp32')
            m = g.put(f'm{name}.{j}','M',cost,(a,d),(b,d),(free_c.get(key),d))
            free_b[bslot] = m
        free_a[key] = m
        if name == 'R0' and not control:
            prime = g.put('primeQ','MTE1',0,(init,0))
            free_q.update({slot:prime for slot in range(min(n,2))})
        waits.append(max(0,g.end(landing)-max(g.end(m)+d,g.end(g.last.get('FIX')))))
        f = g.put('fix'+name,'FIX',transfer('FIXPIPE',16384 if rot else 32768),
                  (m,d),(landing,0))
        free_c[key] = f
        if rot:
            q_ready[i] = []
        releases = []
        for l in range(2):
            last = g.end(g.last.get(f'V{l}'))
            stalls.append((name,l,max(0,g.end(f)+d-last)))
            if rot:
                snap = vf('snapshot',l,name,(f,d),(tables[l],d))
                releases.append((snap,d))
                out = (f'out{i-2}.{l}' if i>=2 else None,d)
                vf('norm',l,name,out if early_out_wait else (None,0))
                prep = vf('prep',l,name,out,(pack.get((s,l)),d))
                if not control:
                    qfree = free_q[s]
                    q = g.put(f'q{i}.{l}', f'MTE3.{l}', reverse,(prep,d),(qfree,d))
                    pack[s,l] = q
                    q_ready[i].append(q)
                    continue
                vf('simd20',l,name)
            else:
                selected = vf('select',l,name,(f,d))
                releases.append((selected,d))
            codec = vf('codec',l,name)
            g.put(f'out{i}.{l}', f'MTE3.{l}', transfer('MTE3',512)+transfer('MTE3',32),(codec,d))
        landing = g.put('release'+name,None,0,*releases)
    done = g.put('drain',None,dispatch,(landing,d),*( (g.last[f'MTE3.{l}'],d) for l in range(2)))
    result = dict(cycles=g.end(done), exposed_ready_after_first=sum(
        t for name,l,t in stalls if name!='R0' and l == 0), fix_credit_gap=sum(waits))
    if detail:
        path = []
        while done:
            path.append(done)
            done = g.events[done]['parent']
        result.update(critical_path=path[::-1],busy=dict(g.busy), events=g.events, ready_gaps=stalls)
    return result


def trace():
    m = json.loads((W/'slot-01/rot-aic-m64-v1/CASE8_FRAME_METRICS.json').read_text())
    src = json.loads((W/'FINAL_RESULTS.json').read_text())
    assert src['elf_sha256'] == m['elf_sha256']
    sums = defaultdict(int)
    for role in ['AIV0','AIV1']:
        frames = m['frames'][role]
        for i in range(2,7):
            f = frames[i]
            window = [b-a for a,b in f['vector_command_envelopes']]
            assert len(window) == 56
            sums['norm_pack_soa'] += sum(window[:4])
            for j in range(4,56,13):
                sums['canonical'] += window[j]
                sums['mips'] += window[j+1]
                sums['restore'] += window[j+2]
                sums['rank_init_pack'] += sum(window[j+3:j+13])
            delta = f['last_label_vf']['retired']-frames[i-1]['last_label_vf']['retired']
            sums['interval'] += delta
            sums['residual'] += delta-sum(window)
    ticks = {k:v/10 for k,v in sums.items()}
    slope = (src['primary']['8']['ticks']['active_core_ticks']-src['primary']['4']['ticks']['active_core_ticks'])/4
    ticks['retained'] = round(ticks['interval']-ticks['mips']-ticks['rank_init_pack'],3)
    ticks['spare_at_old_slope'] = round(slope-ticks['retained'],3)
    assert slope == 13195.25
    return ticks


def main():
    report = dict(units='analytical cycles except trace_ticks', profile=p['soc_name'],
                  vector_budgets=work, UB=ub, dynamic=dynamic, L1=l1, L1_bytes=cbuf,
                  trace_ticks=trace(), scenarios={})
    for n in range(9):
        events = order(n)
        assert [x for x in events if x[0]=='R'] == [f'R{i}' for i in range(n)]
        assert [x for x in events if x[0]=='P'] == [f'P{i}' for i in range(n)]
        for i in range(n):
            assert events.index(f'R{i}') < events.index(f'P{i}')
            if i+2 < n:
                assert events.index(f'P{i}') < events.index(f'R{i+2}')
        sim(n)
    for title, opts in [('base',{}),('early_output_wait',dict(early_out_wait=True)),('slower_vector',dict(vector_cost=2)),
                        ('slower_ssbuf',dict(reverse=854)),('late_boot',dict(delay=4800)),
                        ('lane_skew',dict(extra_skew=256)),('simd20_control',dict(control=True))]:
        runs = {n:sim(n,**opts) for n in [1,2,4,5,8]}
        slope = (runs[8]['cycles']-runs[4]['cycles'])/4
        report['scenarios'][title] = dict(options=opts, runs=runs, slope=slope)
        print(title,[v['cycles'] for v in runs.values()],slope,runs[8])
    print(report['trace_ticks'])
    report['base4'] = sim(4,detail=True)
    (HERE/'cpm.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
