"""Summarize serial CAModel dumps. Kernel span = last done minus first start."""
import collections
import hashlib
import json
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
report = Path(__file__).parent
results = {}
for path in sorted(root.glob("*.log")):
    log = path.read_text()
    if "PASS" not in log or "Total tick:" not in log:
        continue
    spans, dma, windows = [], [], []
    counts = collections.Counter()
    drains = []
    for trace in (root/path.stem).glob("*.instr_log.dump"):
        source = trace.read_text()
        spans.extend((int(a), int(b)) for a,b in re.findall(r"start: (\d+), tick: (\d+).*?done\+",source))
        for name in ["MMAD ", "SET_FLAG ", "WAIT_FLAG ", "SET_CROSS_CORE ", "WAIT_FLAG_DEV "]:
            counts[name.strip()] += source.count(") "+name)
        issued = trace.with_name(trace.name.replace("instr_log", "instr_popped_log")).read_text()
        for name in ("SET_CROSS_CORE", "WAIT_FLAG_DEV"):
            counts[name+"_issued"] += issued.count(") "+name+" ")
        start = None
        last_store = None
        flags = collections.Counter()
        for line in source.splitlines():
            if "FLAG  PIPE:" in line:
                flag = re.search(r"(SET|WAIT)_FLAG  (PIPE:.*?FLAG ID:[0-9a-fx]+)", line)
                if flag:
                    flags[flag[2]] += 1 if flag[1]=="SET" else -1
            if "WAIT_FLAG  PIPE:VEC, TRIGGER PIPE:MTE3" in line:
                start = int(line[8:16])
            if "Src:UB, Dst:OUT" in line:
                addr, ub, _, stride = [int(x,16) for x in re.findall(r"X[DNMT]:X\d+=0x([0-9a-f]+)",line)]
                size = stride & 0xffffffff
                assert addr%32 == ub%32 == size%32 == 0
                dma.append((addr,size))
                last_store = int(line[8:16])
            if "WAIT_FLAG  PIPE:MTE3, TRIGGER PIPE:SCALAR" in line and start is not None:
                if last_store is not None:
                    drains.append(int(line[8:16])-last_store)
                    last_store = None
                windows.append(int(line[8:16])-start)
                start = None
        assert not any(flags.values()), (trace, flags)
        assert last_store is None
    assert counts["SET_CROSS_CORE_issued"] == counts["WAIT_FLAG_DEV_issued"]
    assert min(drains)>=0
    ordered = sorted(dma)
    if not path.stem.startswith("raw"):
        assert all(a+n<=b for (a,n),(b,_) in zip(ordered,ordered[1:]))
    kernels = []
    for a,b in sorted(spans):
        if kernels and a<=kernels[-1][1]:
            kernels[-1][1] = max(kernels[-1][1],b)
        else:
            kernels.append([a,b])
    results[path.stem] = dict(ticks=int(re.search(r"Total tick: (\d+)",log)[1]),
        spans=[b-a for a,b in kernels], counts=counts, ub_to_gm_sizes=collections.Counter(n for _,n in dma),
        ub_to_gm_bytes=sum(n for _,n in dma), max_v_to_mte3_to_scalar=max(windows,default=0),
        store_to_drain_range=[min(drains),max(drains)],
        console=[s for s in log.splitlines() if s.startswith(("PASS","stats "," rmse"))])
    print(path.stem,results[path.stem])
hashes = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
          for pattern in ("*/bin/*","*/lib/libtq_e8*.so","camodel-config-2/config_stars.json")
          for p in root.glob(pattern) if p.is_file()}
(report/"measurements.json").write_text(json.dumps(dict(runs=results,sha256=hashes),indent=2)+"\n")
