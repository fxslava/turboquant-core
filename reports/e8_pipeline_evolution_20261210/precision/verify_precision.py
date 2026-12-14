"""Finite E8 host pre-code gate. No device-performance claim is made.

Run with OPENBLAS_NUM_THREADS=1 python3 verify_precision.py.
The reference has BF16 activations and reconstruction, native FP32 intermediates.
The precise operation order is recorded in source_contract.json.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CANONICAL = Path('/mnt/c/ascend-kernel-skills') if os.name != 'nt' else Path('C:/ascend-kernel-skills')
PRODUCTION = Path('/mnt/c/vllm-ascend/vllm_ascend/attention') if os.name != 'nt' else Path('C:/vllm-ascend/vllm_ascend/attention')
SEED = 20261210
F32 = np.float32
SKILLS = ['ascend-software-pipeline-architecture', 'ascend-mix-aic-aiv-dualdst',
          'ascend-pipelined-kernel-and-fast-verify', 'ascend-950pr-vector-simd',
          'ascend-351x-simt-simd-hybrid', 'ascend-950pr-simt-dynamic-ub',
          'ascend-hardware-free-sparse-verification']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bf16(values):
    array = np.asarray(values, dtype=F32)
    words = array.view(np.uint32)
    rounded = (words + np.uint32(0x7fff) + ((words >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(F32)


def ordered_bf16(values):
    words = bf16(values).view(np.uint32) >> 16
    # Collapse the two zeros; adjacent nonzero values are adjacent integers.
    magnitude = words & 0x7fff
    return np.where(words & 0x8000, 0x8000 - magnitude, 0x8000 + magnitude).astype(np.int32)


def hadamard(values):
    result = np.asarray(values, dtype=F32).copy()
    for stride in [1, 2, 4, 8, 16, 32, 64, 128]:
        if stride >= result.shape[-1]:
            break
        pair = result.reshape(*result.shape[:-1], -1, 2, stride)
        low, high = pair[..., 0, :], pair[..., 1, :]
        result = np.concatenate((low + high, low - high), axis=-1).reshape(result.shape)
    return result


def signs():
    state = 0x5f3759df + 256
    result = []
    for _ in range(256):
        state = (state * 1664525 + 1013904223) & 0xffffffff
        result.append(1 if (state >> 16) & 1 else -1)
    return np.asarray(result, dtype=F32).reshape(8, 32)


def rotate(raw):
    panel = np.asarray(raw, F32).reshape(-1, 8, 32)
    inner = hadamard(panel) * signs()
    return hadamard(inner.transpose(0, 2, 1)).transpose(0, 2, 1).reshape(-1, 256).copy()


def decode_q2(labels):
    """Independent NumPy translation of canonical e8_label_coordinates."""
    labels = np.asarray(labels, np.int32)
    a = 2 * ((labels >> 14) & 1) + ((labels >> 15) & 1) - 2
    b, c, d, e, f, g, h = [((labels >> bit) & 3) - 2 for bit in range(0, 14, 2)]
    projected = np.stack((a, a+2*b, a-2*b+2*c, a-2*c+2*d,
                          a-2*d+2*e, a-2*e+2*f, a-2*f+2*g+2*h, a-2*g+2*h), -1)
    shifted = projected + 4
    integer = (shifted & 7) - 4
    half = np.where(integer < 0, integer+4, integer-4)
    parity = np.sum((shifted >> 3) & 1, axis=-1, keepdims=True) & 1
    hp = parity ^ (np.sum(integer < 0, axis=-1, keepdims=True) & 1)
    axes = np.arange(8)

    def repair(candidate, p):
        positive = candidate >= 0
        priority = (np.abs(candidate) << 8) | np.where(positive, 128+7-axes, axes)
        index = priority.argmax(-1)
        return candidate + (axes == index[..., None]) * p * np.where(positive, -8, 8)

    integer, half = repair(integer, parity), repair(half, hp)
    intnorm, halfnorm = np.sum(integer*integer, -1), np.sum(half*half, -1)
    choose = (halfnorm < intnorm) | ((halfnorm == intnorm) & (half[..., 0] < integer[..., 0]))
    return np.where(choose[..., None], half, integer).astype(np.int8)


def pair_sum(terms):
    while terms.shape[-1] > 1:
        terms = terms[..., 0::2] + terms[..., 1::2]
    return terms[..., 0]


def normalize(rotated):
    values = np.asarray(rotated, F32) * F32(1/16)
    squares = (values*values).reshape(-1, 2, 16, 8)
    accumulated = squares[:, :, 0].copy()
    for chunk in range(1, 16):
        accumulated = accumulated + squares[:, :, chunk]
    scale = np.sqrt(pair_sum(accumulated.reshape(-1, 16)) * F32(1/256))
    scale = np.where(scale == 0, F32(1), scale)
    return (values/scale[:, None]).reshape(-1, 8), scale.astype(F32)


def nearest(queries, points, mode='distance', dtype=F32):
    labels = np.empty(len(queries), dtype=np.uint16)
    for first in range(0, len(queries), 32):
        q = queries[first:first+32].astype(dtype)
        p = points.astype(dtype)
        if mode == 'distance':
            delta = q[:, None, :] - p[None, :, :]
            distance = pair_sum(delta * delta)
        elif mode == 'score':
            distance = pair_sum(p*p)[None, :] - F32(2)*(q @ p.T)
        elif mode == 'score_tree':
            dot = pair_sum(q[:, None, :] * p[None, :, :])
            distance = pair_sum(p*p)[None, :] - F32(2)*dot
        elif mode == 'bf16_intermediates':
            delta = bf16(q[:, None, :]-p[None, :, :])
            terms = bf16(delta*delta)
            while terms.shape[-1] > 1:
                terms = bf16(terms[..., 0::2]+terms[..., 1::2])
            distance = terms[..., 0]
        else:
            raise ValueError(mode)
        labels[first:first+len(q)] = distance.argmin(-1)
    return labels


def reconstruct(labels, scale, points):
    return bf16(points[labels].reshape(-1, 256)*scale[:, None])


def metrics(actual, expected):
    a, e = np.asarray(actual, np.float64).reshape(-1, 256), np.asarray(expected, np.float64).reshape(-1, 256)
    na, ne = np.linalg.norm(a, axis=1), np.linalg.norm(e, axis=1)
    both_zero = (na == 0) & (ne == 0)
    cosine = np.divide((a*e).sum(1), na*ne, out=np.zeros(len(a)), where=(na*ne != 0))
    cosine[both_zero] = 1
    ulps = np.abs(ordered_bf16(actual)-ordered_bf16(expected))
    return dict(cosine_similarity=float(cosine.min()), max_bf16_ulp=int(ulps.max()),
                bf16_words_different=int(np.count_nonzero(ulps)),
                pre_cpp_cosine_pass=bool(cosine.min() >= .995),
                quantum_check=bool(ulps.max() <= 1),
                passed=bool(cosine.min() >= .995))


def main():
    start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    q2 = decode_q2(np.arange(65536))
    points = q2.astype(F32)*F32(.5)
    h256 = hadamard(np.eye(256, dtype=F32))
    pi = rotate(np.eye(256, dtype=F32)).T
    inner_matrix = np.kron(np.eye(8,dtype=F32),hadamard(np.eye(32,dtype=F32)))
    outer_matrix = np.kron(hadamard(np.eye(8,dtype=F32)),np.eye(32,dtype=F32))
    independent_pi = outer_matrix @ np.diag(signs().reshape(-1)) @ inner_matrix
    assert np.array_equal(pi,independent_pi)
    assert np.array_equal(pi @ pi.T, np.eye(256, dtype=F32)*256)
    assert np.array_equal(h256 @ h256.T, np.eye(256, dtype=F32)*256)
    assert np.all(q2.astype(np.int32).sum(-1) % 4 == 0)
    unique, first_labels = np.unique(q2, axis=0, return_index=True)
    assert len(unique) == 65536, 'Finite label semantics must not be deduplicated silently'
    audit_labels = np.array([0,1,7,31,255,256,1023,32767,32768,65535],np.uint16)
    assert np.array_equal(nearest(points[audit_labels],points),audit_labels)
    assert np.array_equal(nearest(points[audit_labels[::-1]],points),audit_labels[::-1])
    assert np.array_equal(bf16(np.array([1.00390625,1.01171875,-1.00390625],F32)),np.array([1,1.015625,-1],F32))
    norm = (points*points).sum(-1)
    origin = np.flatnonzero(norm == 0).item()
    neighbor = np.flatnonzero(norm == norm[norm > 0].min())[0]
    midpoint = (points[origin]+points[neighbor])*F32(.5)
    below, above = midpoint.copy(), midpoint.copy()
    coordinate = np.flatnonzero(midpoint)[0]
    below[coordinate] = np.nextafter(midpoint[coordinate], F32(0))
    above[coordinate] = np.nextafter(midpoint[coordinate], F32(np.copysign(np.inf, midpoint[coordinate])))
    edge = np.zeros((4,256), F32)
    edge[:, :8] = np.stack([np.zeros(8,F32),midpoint,below,above])
    edge[1:,8:245],edge[1:,245:247],edge[1:,247:249] = 1,3,.5
    # Exact inverse rotation maps these cache-basis boundary rows to BF16 raw inputs,
    # except the intentional adjacent-FP32 perturbations, retained as quantizer-only tests.
    raw_edge = bf16((edge*F32(16)) @ pi / F32(256))
    random_raw = bf16(rng.normal(size=(28,256)).astype(F32)*np.exp2(np.arange(28)%7-3)[:,None])
    impulse = np.zeros((4,256),F32)
    impulse[np.arange(4),[0,31,32,255]] = [1,-.5,2,-4]
    # Wide exponent cancellation is deliberately represented; one exponent range
    # cannot prove reassociation safe on every legal BF16 input.
    cancellation = bf16(rng.normal(size=(4,256)).astype(F32))
    cancellation[:,0] = F32(2**16)
    cancellation[:,1] = F32(-2**16)
    raw = np.concatenate([np.zeros((1,256),F32),random_raw,impulse,raw_edge,cancellation])
    assert np.var(raw[1:]) > 0 and np.linalg.norm(raw[1:]) > 0
    rotated = rotate(raw)
    queries, scale = normalize(rotated)
    labels = nearest(queries, points)
    expected = reconstruct(labels, scale, points)
    assert np.var(expected[1:]) > 0 and np.linalg.norm(expected[1:]) > 0
    expected_labels64 = nearest(queries, points, dtype=np.float64)
    exact_reconstruction = reconstruct(expected_labels64,scale,points)
    independent = metrics(expected,exact_reconstruction)
    independent['label_differences'] = int(np.count_nonzero(labels != expected_labels64))

    variants = []
    counterexamples = []

    def evaluate(name, transformed=None, mode='distance', q_override=None):
        candidate_rotated = rotated if transformed is None else transformed
        q, s = normalize(candidate_rotated)
        if q_override is not None:
            q = q_override(q)
        candidate_labels = nearest(q,points,mode)
        output = reconstruct(candidate_labels,s,points)
        result = dict(idea=name,**metrics(output,expected),
                      label_differences=int(np.count_nonzero(candidate_labels != labels)),
                      rotation_max_abs_error=float(np.max(np.abs(candidate_rotated-rotated))),
                      transform_bf16_max_ulp=int(np.max(np.abs(ordered_bf16(candidate_rotated)-ordered_bf16(rotated)))))
        result['decoded_output_passed'] = result['passed']
        result['transform_quantum_check'] = result['transform_bf16_max_ulp'] <= 1
        result['earlier_joint_gate_would_pass'] = result['passed'] and result['quantum_check'] and result['transform_quantum_check']
        if not result['earlier_joint_gate_would_pass']:
            bad_rows = np.flatnonzero(np.any(ordered_bf16(output) != ordered_bf16(expected),axis=1))
            if not len(bad_rows):
                bad_rows = np.flatnonzero(np.any(ordered_bf16(candidate_rotated) != ordered_bf16(rotated),axis=1))
            bad = bad_rows[0]
            counterexamples.append(dict(idea=name,row=int(bad),raw_bf16_words=(raw[bad].view(np.uint32)>>16).tolist(),
                                        expected_bf16_words=(expected[bad].view(np.uint32)>>16).tolist(),
                                        actual_bf16_words=(output[bad].view(np.uint32)>>16).tolist()))
        variants.append(result)
        return result

    # Replacing a nonlinear finite-codebook projection with a linear matrix is
    # not a valid algebraic fusion. Test a genuine rotation-stage ablation too.
    panel = raw.reshape(-1,8,32)
    ablated = (hadamard(panel)*signs()).reshape(-1,256)
    evaluate('reject_remove_outer_H8_rotation',ablated)
    dense_fusion = evaluate('explore_dense_Pi_fusion',raw @ pi.T)
    dense_dot_fusion = evaluate('explore_dense_Pi_plus_SIMD_dot_tree', raw @ pi.T, mode='score_tree')
    evaluate('explore_BF16_rotation_landing',bf16(rotated))
    evaluate('explore_FP16_query',q_override=lambda q:q.astype(np.float16).astype(F32))
    evaluate('explore_BF16_query',q_override=bf16)
    evaluate('explore_dot_score_rewrite',mode='score')
    evaluate('explore_all_BF16_search_intermediates',mode='bf16_intermediates')

    # Accepted ideas preserve algorithmic operations. Independent layout models
    # change candidate/group lane placement without reassociating floating math.
    simd_labels = np.empty_like(labels)
    simt_labels = np.empty_like(labels)
    for group in range(32):
        grouped = queries.reshape(-1,32,8)[:,group]
        simd_labels.reshape(-1,32)[:,group] = nearest(grouped,points)
        # Warp tree: each of eight axes is a lane; xor1/xor2/xor4 combines
        # adjacent terms in exactly the reference tree, not an arbitrary sum.
        best_distance = np.full(len(grouped),np.inf,F32)
        best_label = np.zeros(len(grouped),np.uint16)
        for chunk in range(0,65536,512):
            delta = grouped[:,None,:]-points[None,chunk:chunk+512,:]
            distance = pair_sum(delta*delta)
            local = distance.argmin(-1)
            value = distance[np.arange(len(grouped)),local]
            use = value < best_distance
            best_distance = np.where(use,value,best_distance)
            best_label = np.where(use,local+chunk,best_label).astype(np.uint16)
        simt_labels.reshape(-1,32)[:,group] = best_label
    assert np.array_equal(labels,simd_labels) and np.array_equal(labels,simt_labels)
    accepted = []
    for slot,name,mapped in [('slot-01','stage_preserving_rotation_plus_finite_SIMD_epilogue_control',labels),
                             ('slot-02','pure_PIPE_V_finite_distance_search',simd_labels),
                             ('slot-03','SIMT_1024_thread_warp_finite_search',simt_labels)]:
        accepted.append(dict(slot=slot,idea=name,**metrics(reconstruct(mapped,scale,points),expected),
                             label_differences=int(np.count_nonzero(mapped != labels)),
                             transform_bf16_max_ulp=0,transform_passed=True,
                             numerical_gate_only=True,device_verified=False))

    accepted[0] = dict(dense_dot_fusion,slot='slot-01',idea='dense_BF16_Pi_Cube_fusion_plus_SIMD_dot_tree',
                       numerical_gate_only=True,device_verified=False,
                       native_accumulation_binding='NumPy FP32matmul precode model; actual Cube rounding remains device verification')
    boundary_labels=nearest(np.stack([midpoint,below,above]),points)
    boundary64=nearest(np.stack([midpoint,below,above]),points,dtype=np.float64)
    contract = dict(reference='D256 finite E8, BF16 activation/output, native FP32 accumulation and fixed trees',
                    reference_rationale='BF16 operands with FP32 native accumulation is explicit; rounding every arithmetic intermediate to BF16 is separately tested and rejected when inaccurate.',
                    rotation='FP32 H32 butterflies over8 groups; multiply LCG signs; FP32 H8 butterflies; no BF16 cast between these stages',
                    rms='rotated/16; FP32 squares;16 chunk additions per half in existing order; adjacent-pair tree over16; native sqrt(sum/256); zero scale->1',
                    search='65536 finite points from canonical residual-shaping decoder; FP32 subtract/square; adjacent-pair8 tree; min label ties',
                    output='BF16_RNE(point[label]*FP32_scale) in cache basis; packet labels uint16 and scales FP32',
                    acceptance='Latest user steering: pre-C++ primary gate worst per-row cosine>=0.995. BF16 maxULP and transform drift are separate quantum diagnostics and do not alone veto exploration. Final inductive quantum check remains separately required. Compare candidate E8 reconstruction to reference E8 reconstruction, not raw activations.',
                    nonlinear_transition='Project(label) is followed by modulo/parity/shaping; no linear matrix equals complete finite E8 encode map',
                    production_source_sha256={str(PRODUCTION/n):sha(PRODUCTION/n) for n in ['turboquant_codec.py','turboquant_reference_cache.py']},
                    convention_difference='Original CPU production exhaustive distance uses FP64; native FP32 reference is audited separately against it. No device binary64 emulation is proposed.',
                    independent_FP64_audit=independent,
                    quantizer_only_boundary=dict(labels_FP32=boundary_labels.tolist(),labels_FP64=boundary64.tolist(),origin=int(origin),neighbor=int(neighbor)))
    grounding={str(CANONICAL/s/'SKILL.md'):sha(CANONICAL/s/'SKILL.md') for s in SKILLS}
    for filename,value in [('source_contract.json',contract),('SKILL_GROUNDING.json',grounding),('counterexamples.json',counterexamples)]:
        (HERE/filename).write_text(json.dumps(value,indent=2)+'\n')
    result=dict(seed=SEED,rows=len(raw),queries=len(queries),labels_per_query=65536,
                input_dtype='BF16',output_dtype='BF16',accumulator='native FP32',
                variants=variants,accepted=accepted,independent_FP64_audit=independent,
                oracle_self_audit=['independent Kronecker Pi equals staged basis','Pi PiT=256I',
                                   'all65536 finite points unique','all doubled points satisfy E8 parity',
                                   'selected exact codepoints encode to their label','reversed query order invariant',
                                   'BF16 ties-to-even known cases','zero row has scale1',
                                   'random+impulse+cancellation+midpoint+adjacentFP32 fixtures',
                                   'nonzero reference norm and variance','FP64 exhaustive comparison'],
                elapsed_host_seconds=time.perf_counter()-start,device_timing=None,
                gate_policy='pre_cpp_cosine_primary_0.995_quantum_diagnostic_per_latest_user',
                exploration_accepted=[v['idea'] for v in variants if v['pre_cpp_cosine_pass']],
                script_sha256=sha(Path(__file__)),python=sys.version,numpy=np.__version__)
    (HERE/'precision_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['seed','rows','queries','accepted','independent_FP64_audit','elapsed_host_seconds']}))


if __name__ == '__main__':
    main()
