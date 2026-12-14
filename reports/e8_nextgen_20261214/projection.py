"""Host research only. Reuse the frozen Wave 6 quantized fixture and staged math.
Run python -B projection.py with NumPy. No device, harness or production writes.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
W = HERE.parent / 'e8_pipeline_evolution_20261210'
H = W / 'wave6/slot-02/rot-hybrid-host-v1'
F = H / 'fixtures'


def module(path):
    spec = importlib.util.spec_from_file_location('study', W/path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def get(name, dtype=np.float32):
    return np.fromfile(F/(name+'.bin'), dtype)


o = module('precision/verify_precision.py')
old = module('idea4/fast-path/probe_fast_path.py')
q2 = get('prototype_q2_f32').reshape(8, 64).T
p = get('prototype_f32').reshape(8, 64).T
bias = get('prototype_bias_f32')
meta = get('channel_metadata_u32', np.uint32).reshape(64, 8)
gains = get('tables', np.uint8)[139584:139608].view(np.float32)
book = get('codebook_q2_i8', np.int8).reshape(-1, 8)
scaled = get('codebook_scaled_f32').reshape(-1, 8)
lookup = {row.tobytes(): i for i, row in enumerate(book)}
pi = np.load(H/'PiT_f32.npy')
raw = (get('raw_bf16', np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(-1, 256)
table_hash = hashlib.sha256((F/'tables.bin').read_bytes()).hexdigest()
assert table_hash == json.loads((H/'ROTATION_TABLE_CONTRACT.json').read_text())['table_sha256']
assert np.array_equal(pi, o.rotate(np.eye(256, dtype=np.float32)))
assert np.array_equal(pi.T @ pi, np.eye(256)*256)
assert np.all(np.abs(pi) == 1) and len(lookup) == 56881
assert np.array_equal(q2 * np.float32(.5) * gains[meta[:, 5], None], p)
assert np.array_equal(bias, -o.pair_sum(p*p)*np.float32(.5))
tuples = np.column_stack((q2, p, bias, meta))
unique = np.sort(np.unique(tuples, axis=0, return_index=True)[1])
special = np.array([0, 2, 6, 18])
project = np.setdiff1d(unique, special)
assert len(project) == 16 and {26, 27}.issubset(project)
assert np.all(p[special, 2:] == 0)


def address(mag):
    key = (mag >> 1) @ (4**np.arange(8))
    return (key >> 8) + ((mag[:, 0] & 1) << 8), key & 255


def tables():
    mag, first = np.unique(np.abs(book.astype(np.int32)), axis=0, return_index=True)
    row, low = address(mag)
    occupied = set()
    offset = np.zeros(512, np.uint32)
    base = np.full(2304, 0xffffffff, np.uint32)
    for k in sorted(set(row), key=lambda r: (-sum(row == r), r)):
        target = low[row == k]
        start = 0
        while not occupied.isdisjoint(start + target):
            start += 1
        occupied.update(start + target)
        offset[k] = start
        base[start + target] = first[row == k]
    nib = np.zeros(256, np.uint32)
    for mask in range(16):
        for neg in range(16):
            indices = [i for i in range(4) if (mask >> i) & 1]
            compact = sum(((neg >> i) & 1) << j for j, i in enumerate(indices))
            nib[(mask << 4) + neg] = compact + (16 << len(indices))
    assert len(occupied) == len(mag) == 1371
    return offset, base, nib, dict(patterns=len(mag), active_rows=len(set(row)),
                                   last_index=int(max(occupied)), bytes=offset.nbytes+base.nbytes+nib.nbytes)


off, base, nib, layout = tables()


def rank(x):
    mag = np.abs(x.astype(np.int32))
    row, low = address(mag)
    nz = (mag != 0) @ (2**np.arange(8))
    neg = (x < 0) @ (2**np.arange(8))
    neg &= np.where(mag[:, 0] & 1, 127, 255)
    a = nib[((nz & 15) << 4) + (neg & 15)]
    b = nib[(nz & 240) + (neg >> 4)]
    value = base[off[row]+low]
    assert np.all(value < len(book))
    return value + (a & 15) + (b & 15) * (a >> 4)


assert np.array_equal(rank(book), np.arange(len(book)))


def pack_aux():
    # Native little-endian fixture. AIC consumes the first 512 B as one ZN
    # panel. Each AIV reads the remainder in one transfer. Retain the old ABI.
    data = bytearray(13824)
    def field(at, array, dtype):
        x = np.ascontiguousarray(array, dtype=dtype)
        assert at % 32 == 0 and at+x.nbytes <= len(data)
        data[at:at+x.nbytes] = x.tobytes()
        return np.frombuffer(data, dtype, x.size, at).reshape(x.shape)
    weights = field(0,p[project],'<f4')
    coords = field(512,q2[unique].T,'<i4')
    offsets = field(1152,bias[unique],'<f4')
    ids = field(1248,unique,'<u4')
    direct = field(1344,p[special,:2],'<f4')
    field(1536,off,'<u4')
    field(3584,base,'<u4')
    field(12800,nib,'<u4')
    assert np.array_equal(coords.T, q2[ids]) and np.array_equal(offsets,bias[ids])
    assert np.array_equal(weights,p[project]) and np.array_equal(direct,p[special,:2])
    return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def canonical(x):
    order = np.argsort(-np.abs(x), axis=-1, kind='stable')
    v = np.take_along_axis(x, order, -1)
    sign = np.where(v < 0, -1, 1)
    u = np.abs(v)
    u[:, 7] *= sign.prod(-1)
    return u, order, sign


def restore(channel, order, sign):
    selected = q2[channel].astype(np.int32)
    point = np.abs(selected)*sign
    point[:, 7] = selected[:, 7]*sign[:, 7]*sign.prod(-1)
    x = np.empty_like(point, dtype=np.int8)
    np.put_along_axis(x, order, point, -1)
    return x


def reference(x):
    q, sigma = o.normalize(o.rotate(x))
    u, order, sign = canonical(q)
    score = o.pair_sum(u[:, None, :]*p[None, :, :]) + bias
    winner = np.argmax(score, axis=1)
    assert np.array_equal(unique[score[:, unique].argmax(1)], winner)
    labels = np.array([lookup[t.tobytes()] for t in restore(winner, order, sign)])
    y = o.bf16(scaled[labels].reshape(-1, 256)*sigma[:, None])
    return labels, sigma, y, winner


def dot(x, weights, mode):
    if mode == 'matmul':
        return x @ weights.T
    if mode == 'pair':
        return o.pair_sum(x[:, None, :] * weights[None, :, :])
    assert mode == 'serial'
    v = np.zeros((len(x), len(weights)), np.float32)
    for j in range(x.shape[1]):
        v += x[:, j, None] * weights[None, :, j]
    return v


def evaluate(x, want, variant, mode):
    q, sigma = o.normalize(x @ pi)
    u, order, sign = canonical(q)
    score = np.empty((len(q), len(unique)), np.float32)
    score[:, np.searchsorted(unique, special)] = o.pair_sum(
        u[:, None, :2] * p[None, special, :2])
    if variant == 'fp32':
        main = dot(u, p[project], mode)
    else:
        hi = o.bf16(u)
        lo = o.bf16(u-hi) if variant == 'bf16x2' else np.zeros_like(hi)
        main = dot(np.hstack((hi, lo)), np.tile(q2[project]*np.float32(.5), (1, 2)), mode)
        main *= gains[meta[project, 5]]
    score[:, np.searchsorted(unique, project)] = main
    score += bias[unique]
    winner = unique[score.argmax(1)]
    points = restore(winner, order, sign)
    labels = rank(points)
    assert np.array_equal(book[labels], points)
    y = o.bf16(scaled[labels].reshape(-1, 256)*sigma[:, None])
    assert np.isfinite(y).all() and (sigma > 0).all()
    # Host metric reductions only. The encoder above uses FP32 operands.
    actual, expected = y.astype(np.float64), want[2].astype(np.float64)
    an = np.linalg.norm(actual, axis=1)
    en = np.linalg.norm(expected, axis=1)
    cos = np.divide((actual*expected).sum(1), an*en, out=((an == 0) & (en == 0)).astype(float),
                    where=an*en > 0)
    rel = np.linalg.norm(actual-expected, axis=1) / np.where(en > 0, en, 1)
    d = np.flatnonzero(labels != want[0])
    return dict(min_cos=float(cos.min()), max_row_rel_l2=float(rel.max()),
                mismatched_labels=int(len(d)), first_blocks=d[:8].tolist(),
                max_bf16_steps=int(np.abs(o.ordered_bf16(y)-o.ordered_bf16(want[2])).max()),
                sigma_differences=int(np.count_nonzero(sigma != want[1])),
                gate=bool(cos.min() >= .995 and rel.max() <= 1/128 and np.all(an[en == 0] == 0)))


def main():
    report = dict(scope='host FP32 accumulation proxies, no device claim', table_sha256=table_hash,
                  unique=unique.tolist(), projected=project.tolist(), direct=special.tolist(),
                  inverse_verified_labels=len(book), lut=layout, aux=pack_aux(), seed=202612115, cases={})
    rng = np.random.default_rng(report['seed'])
    fresh = o.bf16(rng.normal(size=(67, 256)).astype(np.float32) *
                   np.exp2(np.arange(67) % 17 - 8)[:, None].astype(np.float32))
    fresh[0:2] = 0
    fresh[1, 31] = 1
    fresh[-4:, 0] = 65536
    fresh[-4:, 1] = -65536
    stress = o.bf16(rng.normal(size=(5120, 256)).astype(np.float32))
    for name, x in [('regular', raw), ('historical', old.fixtures()[0]), ('fresh', fresh), ('stress', stress)]:
        want = reference(x)
        assert np.isfinite(want[2]).all() and np.var(want[2]) > 0
        if name == 'regular':
            for result, frozen in zip(want, [get('labels_u16', np.uint16), get('sigma_f32'),
                                             get('reconstruction_f32').reshape(-1, 256),
                                             get('reference_channels_u32', np.uint32)]):
                assert np.array_equal(result, frozen)
        results = report['cases'][name] = dict(rows=len(x), blocks=len(x)*32)
        for variant in ['fp32', 'bf16x2', 'bf16']:
            for mode in (['pair', 'serial', 'matmul'] if variant != 'bf16' else ['pair']):
                results[variant+'_'+mode] = evaluate(x, want, variant, mode)
        print(name, [(k,v['mismatched_labels'],round(v['min_cos'],8),round(v['max_row_rel_l2'],8))
                     for k,v in results.items() if isinstance(v, dict)])
    (HERE/'projection.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
