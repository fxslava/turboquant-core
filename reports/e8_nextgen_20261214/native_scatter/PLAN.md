# Native per-row E8 placement | design review, 14 December 2026

**Keep Sorted as the arithmetic reference. Test direct row placement in the encoder epilogue. Native per-row placement remains experimental. See the [separate Sorted disposition](../golden_gate/RESULTS.md).** Start with aligned MTE3 label runs and one batched SIMT scatter of exact FP32 sigma words per AIV. No flat GM staging, follow-up scatter kernel, cache initialization or packet read-modify-write. This is a proposed test-only design for Ascend 950PR dav-3510, CANN 9.2.1, quay.io/ascend/vllm-ascend:v0.30.0-a5 pinned as in [release](../release/RESULTS.md). Only host analysis here.

## What changes

[Sorted timings](../polish/TABLES.md) and [placement controls](../release/RESULTS.md) are serial one-block 1C2V CAModel results. Active ticks span first role start to last finish.

| output | N=1 | 2 | 4 | 8 | (8−4)/4 |
|---|---:|---:|---:|---:|---:|
|06 flat Sorted|16232|22707|34869|59341|6118|
|07 grouped permutation|16607|23169|35404|59232|5957|
|07 sequential|16611|23225|35342|59064|5930.5|

07 moves two runs of eight rows per strip in one preselected plane/head. Four DMAs and two uint32 first-row descriptors cannot express independent slots. Its apparent 161 tick slope advantage includes a 535 tick N=4 penalty and just 109 ticks saved at N=8, where total rises 64198 → 64326. Interior lane interval rises 6027.6 → 6061.5. Permuting costs 168 active ticks at N=8 against the same ELF. 06 flat cannot span the packet boundary with two rebased pointers. Treat these as controls with different semantics. Compare new sequential, grouped and random maps on identical inputs and identical candidate ELF. Report setup and end-to-end costs separately.

## Contract and ownership

Follow [packet constants](../../../src/turboquant/common/e8_packet_layout.hpp) and [serving Scatter](../../../src/turboquant/decode/e8/e8_serving.cpp), including head interleave. For strip i, AIV a, local row j, source token t=16i+8a+j within one fixed plane/head stream. Serving flat source row is (plane*tokens+t)*H+h. Share immutable signed int64 slots[t] across heads and K/V. Skip padded t before reading slots. Skip s<0 or s>=num_blocks*block_size before address arithmetic. Validate H,h, power-of-two block size 64…1024, allocation lengths, nonaliasing, aligned plane bases and checked 64-bit products and sums before launch.

    p = (plane ? values : keys) + 4352*((s//64)*H+h)
    r = s%64
    labels = p+64*r                 # 32 uint16 in encoder order
    sigma  = p+4096+4*r             # one FP32 bit pattern

Never overwrite gaps, inactive rows, other packets, heads or planes. Packet stride is 34×128. Rows 63→64 cross the scale area even at H=1. Use 128 B aligned allocations. Each adjacent label pair shares a 128 B line, eight sigmas share a 32 B beat and 32 share a line. Each enabled source owns exactly one (plane,h,s). Reject duplicate valid destinations across the entire job before any writes, including across strips, AIVs and blocks. Require serialized launches or disjoint concurrent ownership, immutable map and no reader until stream completion. A fence cannot resolve duplicate stores.

First bring-up uses host-known slots and a **single writer per physical 128 B line**. Bucket valid records by (plane,h,s//32), route each bucket to one logical block and one AIV across all strips, preserve token identity while packing its input, pad incomplete halves with safe dummy inputs and disabled destinations. Pair halves to retain 16-row Cube geometry. Validate against original token order. Charge packing, padding and any inverse map outside kernel timings. Worst case a long bucket serializes a lane. With unmodified source order, detect split lines in advance and use this owner path or decline admission. Arbitrary unique maps are representable, including one active row per packet. Do not silently drop collisions. GPU-resident maps without such a certificate need upstream ownership or a separately costed dispatcher.

A second admission level can keep original order only after confirming independent exact-word global stores and disjoint aligned DMA beats preserve adjacent writers on this target, including concurrent blocks. Stress both orders and simultaneous writes. Never use scalar cached packet stores or dcci on payload. Reserve distinct aligned 128 B dcci lines per (block,role) for diagnostics. Never mix DMA and SIMT writers on a sigma line within a launch. A stale whole-beat merge can erase another lane's update even for distinct rows. A 32 B sigma DMA is legal only for eight complete aligned destinations with values in final order and exclusive ownership. Disable that optimization in the first version.

### Preferred first target for joint K/V batches

The [owner model](owners.py) tests a way around the padding cost of generic line bucketing. Give each head one logical MIX block for the whole launch. In each strip the first eight Cube rows are K, the last eight V, for the same eight source tokens and the same head. AIV0 always owns K and AIV1 always owns V. Each lane is the only writer to every line in its (plane,head) stream. Unique valid slots may be arbitrarily permuted across packets. This needs one common signed WHT matrix for the two halves, disjoint plane allocations and exclusive launch ownership. If those conditions fail, retain the bucket control. Never assign two blocks to one head without a proof of disjoint output lines.

The Cube still consumes 16 rows per strip. Use two aligned input descriptors per strip, one per plane, assuming the native input is token-major with 512 B per head and 512H B token pitch. Validate the strided GM→L1 conversion, destination row offsets and final padding against the actual headers before admission. Measure both input descriptors and any required repacking. Fetch eight shared int64 slots once per lane for each strip. That is 64 B of distinct metadata, 128 B of lane reads plus any dispatcher rereads. For a single-head control set H=1. For the H=4 experiment run four MIX blocks and report useful token-head-planes per active tick. One such launch covers 8N tokens for both planes. The single-stream Sorted comparator covers 16N tokens in one plane. Use equal useful work for speed claims.

The [host results](owners.txt) reuse actual Sorted label and scale pairs, permuted to distinguish streams. An independent packet-order oracle checks all bytes including nonuniform prior contents and two exterior guards. All 16 maps at N=1/2/4/8 and 16 repeated writes passed with no shared lines. At N=8 all 512 dense rows are useful. Dense needs 64 label DMAs and touches 64 sigma beats, while seeded random needs 512 and touches 472, summed over VFs. These counts describe addressing. The host test does not execute WHT, measure transactions or validate SIMT ordering. The one-block-per-head rule limits parallelism to H, so compare this schedule with the line-bucket alternative on large jobs.

## Transfer and schedule

Retain the [07 schedule](../release/slot-07/source/tests/sim/kernel/e8_pipeline.cpp) with a new address view. Supply eight int64 destinations per half (64 B aligned slice, pad invalid with −1). Use the same immutable vector for scalar address formation and SIMT, no scalar quantization. Prefer prefetch by MTE2 into private dynamic UB for SIMT and read-only GM address loads for scalar dispatch. Count duplicate reads. Unroll at most eight label descriptors per half. Merge only adjacent enabled source rows with adjacent 64 B destinations in the same packet/head. No sorting label contents. Each run copies 32*k uint16, 64*k bytes, both ends aligned 32 B. No zero-count DMA. For isolated rows issue one 64 B copy each. An affine strided descriptor is optional only after checking stride units, limits and breakpoints. Raw BF16 input 8192 B plus 1024 B labels and 64 B scales per full strip gives 9280 B plus 128 B logical slots vs 8 B grouped, excluding tables and repeat fetches.

One __simt_vf__ via asc_vf_call per half after SIMD packs sigma. Eight active threads load contiguous words and slots, predicate invalid addresses and issue one naturally aligned asc_stcg float each, as in serving. No 4 B DMA. Adjacent words may coalesce, random words can touch eight sectors per half. Do not infer bus transactions from address counts. Alternative for iteration two if scalar setup dominates is one 256-thread VF per half, one 32-thread group per row storing 32 consecutive uint16 and lane zero storing sigma. This follows serving's store widths and removes per-row scalar descriptor reads. Check generated accesses, register pressure and fences. No redundant MTE3 token for a VF-only output. Prefer measured grouped bulk path for certified whole groups as a separate launch specialization.

Keep layout, pure CopyInMicro/ComputeMicro/CopyOutMicro and schedule separate. No flags or barriers in micro bodies. Only constexpr template<unsigned Slot> scalar dispatch, address setup and scheduling. Use schedule-owned VF wrappers for mandatory fences. Maintain SIMD and SIMT as one serialized Vector resource.

* Guard N=0 and inactive logical blocks identically before InitSocState on all roles. Current diagnostic Active requires full 16N rows and N≤8. Model ragged rows with padded input and invalid metadata. Any future multiblock guard must map AIC b and AIV 2b+a consistently.
* Prologue retains resident Pi, Cube-only WHT, depth-two raw and L0 credits, AIV table loads and MTE2_V join. Prime only min(N,2) private slots and metadata credits. Both AIVs send Mode 2 BOOT 8 once, AIC waits late before first delivery. Full M=16 DUAL_DST_SPLIT_M FIX lands eight FP32×256 rows at offset zero in each isolated UB0/1. READY 9 after FIX, FREE 10 quorum after both joined snapshots, before next overwrite. Consume final FREE too. Independent of private output and metadata FREE/READY.
* Steady state issues phase 0 then unrolled pairs 1,0 with guarded lookahead. Wait private MTE3_V before reusing its output. Snapshot then fused normalization to SoA, four batches of 64 groups each with stable eight-phase canonical sort, exact SIMD20 MIPS, signed restore and rank/LUT labels. Preserve V_S(3) retirement and UB visibility at each handoff. Wait metadata MTE2_V before SIMT. After lookup publish V_MTE3(Slot), wait on MTE3 before label copies, return MTE3_V only after final read. Even an empty list must balance credits. Allow DMA overlap with sigma VF on disjoint ranges. Metadata V_MTE2 release only after VF reads retire. Use distinct route/slot IDs 0/1, table 2 and audit all live IDs.
* At SIMT entry require producer completion and UB visibility. Use schedule wrapper with uniform asc_threadfence after all predicated GM stores inside VF, V_S retirement after call, UB visibility before reuse and documented GM completion before publication. Verify scope-specific UB/GM barriers and emitted instructions on pinned headers. V_MTE3 is mandatory for VF-produced DMA sources. Visibility alone cannot retire computation. No hot ALL barriers. If full visibility needs ALL here and narrower ordering cannot be proved, block this design pending a verified path.
* Epilogue after pairs leaves phase 1 for even N or 1,0 for odd N>1. N=1 runs only phase zero. Suppress future reads. Drain only primed private and metadata credits, outstanding stores and all Cube/FIX joins. Terminal MTE3_S and V_S ID 0 before status. Prove capacity-one generations, no double SET, complete both quorum legs and zero residual tokens before re-prime.

## Layout and bank audit

Keep the [07 layout](../release/slot-07/source/e8_wave5_vector_layout.h) intact. One local LocalMemAllocator arena per AIV, no TPipe/TBuf overlay. Extend the 58368 B allocation with metadata at 58368 and 58464 (64+32 pitch), reserve through 58560 and a final 256 B addressable read pad. Declare 58880 dynamic bytes at launch, static zero, below 221184 B/AIV with 8192 B reserve and at least 32768 B DataCache. Check host/device sizes and all VF pointers including the last read. Assert 32 B bases and aligned DMA lengths, add 32 B skew after each live slot with pitch nonzero mod 256.

For physical UB byte b use floor(b/32)%8 plus 8 for b≥131072. The upper half is unused. Snapshot query bases 8224/16448 hit 1/2, landing starts at 0. SoA pitch 1056 and prototype pitch 288 advance one bank. Output pitch 576=512+32+32 advances two. Labels begin at 3/5 and sigma at 3/5 too. Eight 64 B rows start at banks 3,5,7,1 repeated for slot zero. Each row spans two banks. A same-column gather across eight rows aliases pairs. Eight consecutive sigma words share one beat. Metadata starts at 0/3, spans two banks each and slot one can conflict with slot zero output. Prefer early prefetch and contiguous per-row reads. Check actual VF lane accesses and concurrent MTE reads in traces. Base skew alone gives no conflict-free guarantee. GM packet pitch divisible by 256 says nothing about UB contention.

## Reproduce and interpret

Run `python -B model.py > output.txt` here with Python 3.9+ and the archived [trace summary](../polish/sorted-n8-analysis.json). [Model](model.py) and [output](output.txt) use synthetic byte patterns, a full guarded two-plane/four-head cache and an independent destination enumeration. Routing checks original token identity. Dense rows 0…15 need two label runs and touch two scale beats yet share one line. Straddling 63/64 splits packets. One row per packet needs 16 runs and 16 beats. Even/odd interleave across four writers shares 16 label lines and one scale line. Routing removes shared lines. Holes, out-of-range values, empty maps and duplicate distances 1/8/16/32 are covered. This tests addresses and logical ownership only. It cannot certify memory ordering or E8 arithmetic.

### Cost of single-writer routing

The four-writer host stress model rounds every owner queue to a common depth. Dense 16-row routing uses 16 of 64 positions, while the even/odd split uses 32 of 128. Both reach only 25% useful occupancy. Sparse 16-row routing uses 16 of 32. The result is a correctness control. For performance, count useful rows and padding, pack independent buckets from different heads when the device addressing permits it and schedule only nonempty blocks. Retain the grouped fast path for eligible layouts. Measure original-order placement separately once disjoint shared-line writes are proven safe.

### Max-plus sensitivity

From [polish attribution](../polish/TABLES.md), ten lane intervals ending at zero-based strips 2…6. Each stage sums all its VFs per interval. Last column varies one stage ±10% with exposed extra cost 512 ticks, DMA service 600, Cube spacing 1000 and no extra issue. These are scenario bounds.

| stage | measured mean | observed min…max | modeled cadence low…high |
|---|---:|---:|---:|
| snapshot |351.3|93…590| — |
| normalization |1729.1|1460…1945|6366.69…6712.51|
| stable canonical sort |590|590…590|6480.6…6598.6|
| SIMD20 MIPS |1557.2|1554…1562|6383.88…6695.32|
| signed restore |627.6|624…630|6476.84…6602.36|
| rank and labels |759.4|735…791|6463.66…6615.54|
| outside VFs |413|403…428| — |
| entire interval |6027.6|5537…6417| — |

For strip i, R is landing ready, S snapshot complete, L lookup complete, V vector free and D label DMA done. Apply per lane a, both sharing R. Missing predecessors and R0 are zero. C bounds Cube supply spacing, F is feedback after the slower snapshot, I exposed descriptor issue, X exposed metadata wait plus SIMT and fences, B serialized DMA service. Model conservatively acquires output before snapshot.

    S[i,a] = max(R[i], V[i-1,a], D[i-2,a]) + snapshot
    R[i+1] = max(R[i]+C, max_a S[i,a]+F)
    L[i,a] = S[i,a] + norm + sort + MIPS + restore + rank + outside + I
    V[i,a] = L[i,a] + X
    D[i,a] = max(L[i,a], D[i-1,a]) + B
    finish = max_a(max(V[last,a], D[last,a]))

Model uses symmetric lanes over 512 steps, F=128 assumed. Observed last lookup to sigma retirement 462…581 ticks includes queueing and dispatch. No isolated service or start measurement exists. B=600 is a rounded proxy, C=1000 is a nonbinding scenario, neither a calibration. At B≤6000, X=0/128/512/1024 yields 6027.6/6155.6/6539.6/7051.6. B=8000 binds throughout. At X=512, C=5000/7000 gives 6539.6/7000. Seven more exposed descriptors at 16…64 ticks each raise 6539.6 to 6651.6…6987.6. A 512 tick tax needs about 15.6% combined norm and MIPS savings to recover baseline cadence. First measure descriptor issue and SIMT overhead. Preserve arithmetic during placement comparisons.

Outside already contains some waits. Charging new stalls twice, shared bandwidth, mode switches, asymmetric lanes, cold setup, owner packing and final drains limit extrapolation. Do not equate steady interval with finite N slope. The local PipeSim ASCEND_950_ARCHITECTURE.md and profiles/ascend950pr.json specify analytical rates. At 128 B/tick a half's 512 label bytes alone imply four ideal transfer ticks before setup. This cannot price eight launches or prove overlap. Design inputs also include HANDOFF_STATE.md and the requested software pipeline, dual destination, fast verify, vector SIMD, SIMT/SIMD hybrid, dynamic UB and sparse verification skills under C:/ascend-kernel-skills. Prefer pinned source over generic launch examples.

## Future isolated experiment only

1. Read C:/Ascend/ascend-wsl-registry.json afresh. Claim a free slot with unique owner and next generation by checked registry update, recheck ownership before admission and release. No global flock, historical slot reuse assumptions or modifications to archived runners. Separate native source, build, review, immutable runner, logs and named jobs per slot/generation. Pair medium Coder with independent high Reviewer. Allow at most two review iterations before simulation for each C++ or harness change. Build the hybrid first and retain the direct VF alternative only if justified. Stop on unresolved gates. Census owned containers, supervisors and runners to zero before release.
2. Before target admission self-audit independent packet and arithmetic golden, replay [token checks](../release/tokens.py) extended for metadata, both lanes, empty lists and late stores at N=0…8 including 3/5. Inject lost joins, duplicate SET, early reuse and broken ownership. Check disjoint lifetimes, aligned endpoints and event IDs. Compile isolated tests/sim/kernel only on the pinned image. Inspect ISA, VF frames, spill, fence scopes, exact store widths and analyzer findings. No CPU SIMT emulation as evidence.
3. CAModel V1 N=1 first/middle/last, row 63/64, dyadic increasing maxima and distinct seeds per head/plane, ties, zeros, sparse negatives, holes and rejected duplicates. V2 N=2 flip, V3 N=4 wrap, N=8 sustained comparator, plus odd 3/5 drains. Prefill guards and inactive bytes with 0x5A and repeat with distinct nonuniform prior contents. Check every byte outside enabled ranges and exact labels, device-reference sigma bits, frozen quantized BF16 words, cosine and relative L2. Track historical regular row 112 −1 ULP vs host separately, no blanket tolerance. Run packed identity and adversarial permutations across both lanes and multiple logical blocks before broadening ownership. Include repeated updates to previously populated packets.
4. V4 same-ELF FULLLOG plus LOGOFF active, total, wall, marginal, DMA counts, exposed waits and end-to-end including routing. Verify real execution starts and ends, MTE1/Cube/FIX intersections, last UB reads and GM completion. Retain raw diagnostics and resolve each finding against emitted code, schedule and target evidence. The [50 reconciled reports](../golden_gate/ANALYZER.md) apply only to the frozen control hashes. Recheck all new code, especially true SIMT dim3 launches. Require numerical, guard, race and token gates. Leave actual overlap unverified where execution starts are unavailable. Require integrated serving, full-count and hardware validation before production or hardware claims. No target execution, registry action or release change in this session.

## Proposed registry allocation

Reserve no live slots during design. At the next registry claim prefer 06 for frozen controls and 07 for a new generation of the hybrid. Give 08 to the independent packet harness and oracle. Use another free slot for the full SIMT output alternative only if label issue is exposed. Remap busy IDs to free slots. Keep every archived generation read-only. Compare useful rows per end-to-end tick on each identical map, including the host routing work separately in seconds. Use the same frozen BF16 E8 oracle, cosine ≥0.995, worst relative L2 ≤1/128, zero label and BF16 word differences for the frozen suite, and at most one BF16 ULP on varied inputs. Keep native FP32 refinement with no binary64 emulation, bitwise divide/sqrt loops or inter-wave flag resets.
