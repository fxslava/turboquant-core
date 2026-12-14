"""Host address and cadence checks only. Run with Python 3.9+."""
import json
from pathlib import Path
from statistics import mean

trace = json.loads((Path(__file__).parent / "../polish/sorted-n8-analysis.json").read_text())
H, P = 4, 16
plane_size = P * H * 4352


def check(slots, original=None):
    # Fixed value plane, head 2. Compare candidate byte writes to packet enumeration.
    tokens = {s: t for t, s in enumerate(slots) if 0 <= s < P * 64}
    if len(tokens) != sum(0 <= s < P * 64 for s in slots):
        raise ValueError("duplicate")
    gm = bytearray([90]) * (2 * plane_size + 256)
    want = gm.copy()
    lines, beats, labels = {}, set(), {}
    runs = 0

    def data(t):
        if original is not None:
            t = original[slots[t]]
        return bytes((t * 13 + k) % 256 for k in range(64)), (0x3f800000+t).to_bytes(4, "little")

    for t, s in enumerate(slots):
        if not 0 <= s < P * 64:
            continue
        base = 128 + plane_size + (s // 64 * H + 2) * 4352
        l, q = base + 64*(s % 64), base + 4096 + 4*(s % 64)
        assert l % 32 == q % 4 == 0
        runs += t % 8 == 0 or labels.get(t-1) != l-64
        labels[t] = l
        for offset, blob in zip((l, q), data(t)):
            gm[offset:offset+len(blob)] = blob
            lines.setdefault(offset//128, set()).add(t//8 % 4)  # two blocks x two AIV
        beats.add(q//32)
    for packet in range(P):
        start = 128 + ((P+packet)*H+2)*4352
        for r in range(64):
            t = tokens.get(64*packet+r)
            if t is not None:
                a, b = data(t)
                want[start+64*r:start+64*(r+1)] = a
                want[start+4096+4*r:start+4100+4*r] = b
    assert gm == want
    return (len(tokens), runs, len(beats), sum(len(x)>1 for x in lines.values())), gm


print("map: valid, label runs, unique sigma beats, shared lines (before routing)")
for name, slots in dict(dense=list(range(16)), edge=list(range(56,72)),
                        sparse=[64*i+3 for i in range(16)],
                        split=[2*i+j for j in range(2) for i in range(16)],
                        holes=[-1,0,1,1024,63,64,1023,2**63-1],
                        empty=[-1]*16).items():
    counts, reference = check(slots)
    print(name, counts)
    groups = {}
    for s in slots:
        if 0 <= s < 64*P:
            groups.setdefault(s//32, []).append(s)
    # Reserve one of four writers for each bucket, pad its final eight.
    queues = [[] for _ in range(4)]
    for i, g in enumerate(groups.values()):
        queues[i%4].extend(g)
    routed = [q[k] if k < len(q) else -1
              for i in range(0, max(map(len, queues)), 8)
              for q in queues for k in range(i, i+8)]
    assert sorted(x for x in routed if x >= 0) == sorted(x for x in slots if 0 <= x < P*64)
    counts, actual = check(routed, {s:t for t,s in enumerate(slots)})
    assert counts[3] == 0 and actual == reference
    print("  routed: valid / padded capacity, label runs, sigma beats, shared lines",
          counts[0], len(routed), *counts[1:])
for distance in (1, 8, 16, 32):
    try:
        check([7]+[-1]*(distance-1)+[7])
    except ValueError:
        continue
    raise AssertionError("accepted duplicate")
print("routed ownership, payload/guards and duplicate checks passed")
for base in (8224,16448,40544,41120,41056,41632,58368,58464,131072):
    print("bank", base, (base//32)%8 + 8*(base >= 131072))

rows = [r for lane in trace["lanes"] for r in lane["intervals"][1:6]]
m = trace["mean_vf"]
print("interior ticks: min mean max")
for k, v in m.items():
    samples = [r[k] for r in rows]
    assert abs(mean(samples)-v) < 0.051
    print(k, min(samples), v, max(samples))
lags = [lane["sigma"][i]-lane["vf"][18*i+17][0]
        for lane in trace["lanes"] for i in range(2,7)]
print("lookup end to scale retirement", min(lags), mean(lags), max(lags))


def cadence(extra=0, dma=600, cube=1000, delta=0, issue=0):
    # Symmetric lanes. First generation ready at zero.
    ready = vector = 0
    stores = [0, 0]
    for i in range(512):
        snap = max(ready, vector, stores[-2]) + m["SnapshotVF"]
        ready = max(ready+cube, snap+128)
        lookup = snap + m["interval"]-m["SnapshotVF"] + delta + issue
        vector = lookup + extra
        stores.append(max(lookup, stores[-1])+dma)
    return round((stores[-1]-stores[-257])/256, 2)


print("modeled steady ticks: sigma/metadata extra, DMA 600/6000/8000")
for cost in (0, 128, 512, 1024):
    print(cost, [cadence(cost, d) for d in (600,6000,8000)])
print("issue 7 extra runs x 16/64 ticks", [cadence(512, issue=7*x) for x in (16,64)])
print("cube 5000/7000", [cadence(512, cube=c) for c in (5000,7000)])
print("one stage -10% / +10%, extra 512")
for k in ("NormalizeSchedule","CanonicalVF","MipsVF","RestoreVF","LookupVF"):
    print(k, [cadence(512, delta=m[k]*x) for x in (-0.1,0.1)])

