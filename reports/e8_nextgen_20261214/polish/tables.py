"""Generate all comparison tables from cross-checked evidence."""
import json
from pathlib import Path
here=Path(__file__).resolve().parent
data=json.loads((here/'MEASUREMENTS.json').read_text())
names=['Direct late','Norm','Cluster','Combined','Balanced','Drain','Sorted']
choices=['Reference','ITERATE','PRUNE','PRUNE','PRUNE','KEEP control','KEEP']
out=['# Per-variant measurements','', 'Active / total CAModel ticks. Each cell is one LOGOFF run. N=3 and N=5 are odd-tail checks. The first row uses the archived [Direct late run](../pool/MEASUREMENTS.json).','']
def row(*args):
    out.append('| '+' | '.join(str(x) for x in args)+' |')
def head(*args):
    row(*args)
    row('---',*(['---:']*(len(args)-1)))
def ticks(m,mode,n):
    r=m[mode].get(str(n))
    if not r:return '—'
    return f"{r['active_ticks']:,} / {r['total_ticks']:,}"
def entries():
    for i,(k,m) in enumerate(data.items()): yield i,k,m,names[i]
head('Variant','N=1','N=2','N=4','N=8','Marginal','Tick reduction','Decision')
for i,k,m,name in entries():
    row(name,*[ticks(m,'primary',n) for n in (1,2,4,8)],f"{m['marginal']:,.2f}",f"{m['percent_saved']:.2f}%",choices[i])
out+=['','## Odd tails and same-ELF traces','','All FULLLOG active spans agree with their primary. Raw model totals may differ. The original reference has no archived N=2 or N=4 trace in this comparison.','']
head('Variant','Primary 3','Primary 5','Trace 1','Trace 2','Trace 4','Trace 8')
for _,_,m,name in entries():row(name,*[ticks(m,'primary',n) for n in (3,5)],*[ticks(m,'trace',n) for n in (1,2,4,8)])
out+=['','## Interior AIV stage ticks','','Mean lane interval between final label VFs ending at strips 2 through 6, indexed from zero. Ten samples per build. Norm includes sum, sqrt, reciprocal, refinement, sigma pack and query conversion. Restore recovers signed coordinates. Lookup includes rank and packing. Outside is interval minus total reported VF time. VF count is per AIV per strip.','']
head('Variant','VFs','Snapshot','Norm','Sort','MIPS','Restore','Lookup','Outside','Interval')
for i,k,m,name in entries():
    link='../pool/late' if i==0 else k
    row(f'[{name}]({link}-n8-analysis.json)',m['vfs'],*[f'{x:,.1f}' for x in m['stages'].values()])
out+=['','Cluster and Combined use one VF per batch for sort through lookup. Within each fused VF, [attribute.py](attribute.py) partitions its reported duration at the last of eight permutation stores, winner store, last of eight coordinate scatter retirements, and VF retirement. Balanced uses that last scatter to split restore from lookup. These within-VF numbers include dispatch and latency up to each marker. Instructions can overlap. Use the fused sum for comparisons across implementations. Other rows use symbol-level VF durations directly.','']
head('Variant','Paired label MTE3 interior deltas','AIV finish after Cube','N=8 active / 8')
for i,k,m,name in entries():
    row(name,' / '.join(f'{x:,}' for x in m['paired_deltas']),f"{m['aiv_tail']:,}",f"{m['primary']['8']['active_ticks']/8:,.3f}")
out+=['','## Wall time','','Each LOGOFF cell shows **total supervised wall seconds / device synchronization seconds / host oracle load milliseconds**. Total includes process and runtime setup and cleanup. The synchronization interval begins after enqueue. Host validation, runtime setup and teardown are separately recorded in [TIMINGS.csv](TIMINGS.csv), including odd and FULLLOG runs. Post-close verification is nested in copyout and teardown. Wall times reflect concurrent host load.','']
head('Variant','N=1','N=2','N=4','N=8')
for i,k,m,name in entries():
    cells=[]
    for n in ('1','2','4','8'):
        r=m['primary'][n]
        cells.append(f"{r['wall_s']:.3f} / {r['device_measurement_s']:.3f} / {1000*r['oracle_prepare_s']:.3f}")
    row(name,*cells)
out+=['','## Static audit','','Frames are compiler property records including clones. V/P are peak vector and predicate register counts. Raw diagnostics give fatal / warning / info counts from the unsuppressed source scan. See [reconciliation](ANALYZER.md) and [reviews](review/README.md).','']
head('Variant','UB bytes/AIV','Frames','V/P','Max stack B','ID range alerts','Raw diagnostics')
for i,k,m,name in entries():
    s=m['static']
    row(f'[{name}]({k}-analyzer.json.gz)',f"{s['ub']:,}",s['frame_count'],f"{s['peak_v']}/{s['peak_p']}",s['stack_max'],s['codes'].get('AKA2003',0),' / '.join(map(str,s['raw'].values())))
out+=['','## Executables','','Every measured binary is bound to the reviewed SHA-256 digest in each run command.','']
for i,k,m,name in entries():
    d=f'slot-{i:02}' if i else '../pool/slot-01'
    out.append(f"* [{name}]({d}/source/tests/sim/kernel/e8_pipeline.cpp) · [ISA]({d}/isa-{k if i else 'late'}/isa.json) · [Build]({d}/BUILD_RECEIPT.json) · `{m['elf']}`")
(here/'TABLES.md').write_text('\n'.join(out)+'\n')
