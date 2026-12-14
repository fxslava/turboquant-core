"""Verify combined SIMD machine words through SEND and the two changed layouts."""
from itertools import product
from pathlib import Path
import hashlib, json, re

here = Path(__file__).resolve().parent
root = here.parent

def machine_words(slot):
    dis, = (root / slot).glob('isa-*/vec.dis')
    sections = re.split(r'^[0-9a-f]+ <([^>]+)>:\s*$', dis.read_text(), flags=re.M)
    functions = {}
    for symbol, body in zip(sections[1::2], sections[2::2]):
        if '.vector.thread' not in symbol:
            continue
        # Ignore linker padding between adjacent functions.
        end, = re.finditer(r'\bSEND\b', body)
        code = re.findall(r'^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s+', body[:end.end()], re.M)
        assert code and code[-1] == 'c0000017'
        functions[symbol] = code
    return functions

norm, cluster, combined = map(machine_words, ('slot-01', 'slot-02', 'slot-03'))
checks = []
for symbol, code in combined.items():
    origin = 'slot-02' if 'EncodeScheduleVF' in symbol else 'slot-01'
    assert code == (cluster if origin == 'slot-02' else norm)[symbol]
    checks.append(dict(symbol=symbol, origin=origin, words=len(code),
                       sha256_displayed_hex=hashlib.sha256(''.join(code).encode()).hexdigest()))
assert len(checks) == 12

# Adjacent strict comparisons are stable. The zero-one principle suffices for
# a fixed comparison network over totally ordered finite magnitudes.
src = (root / 'slot-03/source/e8_codec.h').read_text()
axes = 'first second third fourth fifth sixth seventh eighth'.split()
exchanges = re.findall(r'ExchangeMicro\(sorted\.(\w+),sorted\.(\w+),order\.(\w+),order\.(\w+),mask\)', src)
repeat, = re.findall(r'pair<(\d+)', src)
assert len(exchanges) * int(repeat) == 28
for values in product([0, 1], repeat=8):
    idx = list(range(8))
    for x,y,a,b in exchanges * int(repeat):
        i,j = axes.index(x), axes.index(y)
        assert (x,y) == (a,b) and j == i + 1
        if values[idx[j]] > values[idx[i]]:
            idx[i], idx[j] = idx[j], idx[i]
    assert idx == sorted(range(8), key=lambda k: -values[k])

# Inverse lane map. No SoA padding reaches a consumer.
written = {}
for row, vector, lane in product(range(8), range(4), range(64)):
    source = 256*row + 64*vector + lane
    target = row*32 + vector*8 + (lane & 7)*264 + (lane >> 3)
    assert target not in written
    written[target] = source
for axis, batch, lane in product(range(8), range(4), range(64)):
    assert written[axis*264 + 64*batch + lane] == 512*batch + lane*8 + axis
assert len(written) == 2048 and max(written) < 8*264
print('12/12 executable SIMD bodies matched, 256 ordering cases, 2048 coordinates.')
(here / 'composition.json').write_text(json.dumps(checks,indent=2) + '\n')
