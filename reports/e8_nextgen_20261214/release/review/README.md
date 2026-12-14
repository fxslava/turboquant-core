# Independent packet review

**Review 1 PASS for bounded CAModel admission.** The [launcher](../run.py) pins the matching ELF, mode, 58,368-byte dynamic UB and [packet runner](../slot-08/e8_fullorbit_runner_rot_hybrid.cpp). Use the shared Wave 4 supervisor and its existing watchdog. This review covers one serial MIX 1C2V launch per case. It grants no serving or silicon qualification.

| Artifact | Verified SHA-256 |
|---|---|
| Frozen Sorted | `f6bda582eff98ebe0deac64c4018af818ab290530dd4df2760c57b028de20704` |
| Scatter | `26dd8d078bb777035bb65631172836da2d58f6651c6c4a7f4dfaaa5922b05b21` |
| Packet runner | `74804e6c172be5b7196b867654cc2eff1c92bb7c5a0de0d02f12b59852f4b4bc` |

## What changed on device

The [source delta](../slot-07/source/tests/sim/kernel/e8_pipeline.cpp) only changes AIV destination addressing and passes metadata through the schedule. The AIC object and all eight SIMD instruction bodies match [Sorted](../../polish/slot-06/source/tests/sim/kernel/e8_pipeline.cpp) byte for byte. The strict dav-3510 builds disable fast math, FTZ and automatic FMA contraction. Both report 90 SIMD sites, zero VF stack arguments and frame bytes, peak 21 vector and 8 predicate registers. Scalar code uses stack-relative loads and stores. Zero-frame evidence applies to VFs.

Both [Sorted](../../polish/slot-06/isa-sorted/vec.dis) and [Scatter](../slot-07/isa-scatter/vec.dis) have five static phase copies with 18 VF calls apiece. The original isa.json opcode pattern skips the contiguous 16-hex-digit VF words. [Independent census](audit.json) parses those words and checks all five instruction sequences. Each executed AIV phase covers snapshot, normalization and four groups of canonical sort, SIMD20, restore and lookup. Every VF has a V→S completion pair and UB DSB #2. The source keeps transfer primitives separate from dispatch, with no scalar tensor math, SIMT or hot global barrier.

## Safety and synchronization

* Each private UB starts with an 8,192-byte FP32 landing at zero. Snapshot slots start at 8,224 and 16,448. SoA starts at 24,672 with pitch 1,056. The two 544-byte output pairs start at 40,544 and 41,120. Aux occupies 41,696…55,007. Eight 288-byte prototype pitches start at 55,040 and leave 1,024 bytes. These pitches shift start groups by 1, 1, 2 and 1 respectively under the 950PR eight-group, 32-byte model. The skew reduces systematic aliasing. Actual contention is unmeasured.
* AIC keeps Pi in L1 and issues four BF16 MMAD panels before the initial Mode 2 BOOT wait. Full M=16 FIX splits to the two landing zones. BOOT 8, READY 9 and RETURN 10 are cross-core events. Both lanes return after the snapshot join, before landing reuse. The last return is drained. Local IDs stay in 0…3. Output reuse waits on MTE3→V before sigma production. V→MTE3 gates both stores, then MTE3→V returns credit. Terminal joins precede status publication on three separate 128-byte lines.
* Replaying the [existing FIFO abstraction](../../polish/fifo.py) for 0…8 strips gives balanced routes and rejects the missing return wait at N=2. This replay covers unchanged dependencies. Finite issue queues and data visibility still require target evidence.

## Packet limits

The runner validates active entries only. Sorted requires contiguous 8-row groups within one 64-row packet, hence N≤4. Scatter supports N≤8 and one selected plane/head region, using distinct 8-aligned bases 0…248. Two GM pointers share the region origin. Scalar dispatch reads one immutable u32 at index 2×strip+lane. It computes the packet start, then emits one 512-byte label DMA and one 32-byte sigma DMA per lane. All transfers have 32-byte alignment. This excludes arbitrary individual-row permutations. Two descriptors add eight logical read bytes per strip. Physical transactions and cache-line traffic remain unmeasured.

The independent block-address calculation covers all 256 legal run positions across the 139,264-byte cache exactly once. It reproduces all 18 expected fixture caches from the sealed label and sigma streams. The runner compares inactive cache bytes, read-only inputs, exterior guards and adjacent sentinels. It checks finalization, role completion and exception dumps. The launcher additionally requires exact labels, BF16 reconstruction and cache bytes, with the established regular N=8 row 112 sigma −1 ULP checked against frozen device output. Device results belong to the case receipts.

## Raw diagnostics and replay

Both [Sorted](../../polish/sorted-analyzer.json.gz) and [Scatter](scatter-analyzer.json.gz) report 50 fatal, 56 warning and two informational findings apiece. The 43 AKA1004 findings cover 42 register API arguments and a raw arena pointer. Six AKA2012 findings apply a SIMT launch rule to SIMD sites. One AKA2001 sums mutually exclusive slot-zero drains and misses the templated return. AKA3002 and AKA3010 cover unresolved layout and event expressions. AKA9003 covers the entry-free ABI header. Neither scan raises AKA2003. The compiled checks and path expansion above explain the disposition without suppressing any finding.

Run `python3 -B audit.py` from this directory in Ubuntu-22.04 with the native builds and fixtures retained. [Source](audit.py) and [output](audit.json) contain the object identities, VF body hashes, descriptor and DMA PCs, fixture census and graph counts.
