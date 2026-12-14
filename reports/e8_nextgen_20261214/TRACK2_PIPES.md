# Track 2 · E8 pipe serialization and ownership

14 December 2026 · Ascend 950PR / `dav-3510` · CANN 9.2.1 · one MIX_AIC_1_2 triplet

**The two AIVs set the observed cadence.** In the five interior intervals of the eight-strip trace, search over 64 channels accounts for 34.0% and the eight rank passes for 22.2% of the mean interval between final label VFs. Both are SIMD. The first design should shorten both paths and remove the rotated GM round trip. A faster rotation alone can increase the time the AIC spends waiting for the AIVs.

## What the trace supports

The [handoff](../../HANDOFF_STATE.md#L1-L7) and [primary results](../e8_pipeline_evolution_20261210/wave6/FINAL_RESULTS.json#L5-L195) cover 1, 4 and 8 complete strips of 16 × 256 BF16. Active spans are 29,433 / 73,222 / 126,003 CAModel ticks. The marginal cost is `(126003 − 73222) / 4 = 13195.25`. The eight-strip mean including entry and drain is 15,750.375. The primary total is 130,823, the same-ELF FULLLOG total 130,570. Both have the same active span. The frozen quantized-reference minimum row cosine is 1.0, with one −1 ULP sigma difference and zero BF16 reconstruction word differences at eight strips.

I read the [Gantt](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/CASE8_GANTT.png), checked its [frame data](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/CASE8_FRAME_METRICS.json), and re-counted the archived FULLLOG retirement records. All strip indices below are zero-based. The first and last paired-label intervals are excluded from the interior sample. The five retained intervals are 13,085 / 13,419 / 13,240 / 13,365 / 13,143 ticks. DMA execution starts are bounded by pop, prerequisites and retirement. The reported 75.54–94.21% any-index overlap with both search frames includes blocked time. Actual simultaneous MMAD and vector retirements appear at 13,756 and 13,885. See the [measured frame report, lines 11–50](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/MEASURED_FRAME_REPORT.md#L11-L50).

### AIV work by stage

For each lane and strip `i = 2…6`, sum `vf_real_execute_time` by VF symbol. Subtract that sum from `retire(last LabelVF[i]) − retire(last LabelVF[i−1])`. Average over ten lane-intervals. Each lane does the work concurrently. The two lane averages are 13,269 and 13,279 ticks. These are command-level measurements with different endpoints from both paired-label MTE3 and the LOGOFF marginal.

| Per AIV per strip | Retired VF commands | Mean model ticks | Share of 13,274 |
|---|---:|---:|---:|
| Sum, sqrt and reciprocal, refined divide | 1 + 1 + 8 | 545 + 277.6 + 1,100.6 | 14.49% |
| Sigma pack and query transpose | 1 + 1 | 83 + 616.4 | 5.27% |
| Stable canonical sort | 4 | 929.6 | 7.00% |
| Maximum inner product search (MIPS), including selection | 4 | **4,512.8** | **34.00%** |
| Restore coordinates | 4 | 654 | 4.93% |
| Label initialization | 4 | 546.8 | 4.12% |
| Rank and sign passes | 32 | **2,942.4** | **22.17%** |
| Pack labels | 4 | 256 | 1.93% |
| Time outside reported VF durations | — | 809.8 | 6.10% |
| Total | **64** | **13,274** | **100%** |

The residual includes dispatch gaps and dependencies. It cannot be assigned entirely to barriers. Removing all MIPS work while holding everything else fixed would leave **8,761.2 ticks** before packing canonical inputs, sending them to L1, returning scores, reducing winners or changing the schedule. The old full-strip FP8 Cube-search path cost [28,787.75 marginal ticks](../e8_pipeline_evolution_20261210/wave6/FINAL_REPORT.md#L54-L58). It used a different, asymmetric producer/consumer topology. Its result motivates measuring the entire replacement.

### Pipe-by-pipe findings

| Engine | Observed behavior and serialization | Consequence for the design |
|---|---|---|
| AIC MTE2 | Four 32,768 B Pi transfers retire at 4,434 / 5,506 / 6,628 / 7,744. Raw0 retires at 7,981. The first raw-ready event orders the invariant loads. Raw7 retires at 14,154. | Keep Pi resident. Enqueue independent initial reads before the blocking rendezvous. Preserve a table-ready edge if raw loads move ahead of Pi. |
| MTE1 | One 8,192 B L0A capture per strip, four 32,768 B L0B loads. Strip 0 B panels retire at 8,188 / 8,332 / 8,460 / 8,588. A1 retires at 8,622 before MMAD0's final panel at 8,679. | Retain one A load, alternate B halves. B reload consumes 128 KiB per strip locally. A projection panel needs a free B half or a different rotation tiling. |
| Cube | Four independent M16 K256 N64 BF16→FP32 outputs per strip. Strip 0 retires at 8,279 / 8,423 / 8,551 / 8,679. The first B panel of strip 2 is ready at 9,329, but Fix0 frees C0 only after its 9,761 transfer. MMAD2 first pops at 9,765. All 32 MMADs retire by 15,513. | A real C-slot lifetime and shared MTE1 queue constrain lookahead. More event numbers cannot make a live accumulator reusable. |
| Fixpipe | Eight whole 16,384 B FP32 **GM** transfers. Pop-to-retirement envelopes span 864–999 ticks. AIC sends both Mode 4 ready signals after each transfer. | Wave 6 already coalesces the four panels. Change the destination and eliminate the GM relay. Splitting into four GM or UB writes would add launch and ownership edges. |
| AIV MTE2 | Per lane, four cold table reads total 6,400 B and finish at 3,165 / 3,524. Input0 arrives at 11,458 / 11,558. For strips 2–6, input DMA envelopes are 652–730 ticks and finish **12,499–13,680 ticks before** the preceding strip's last label VF. | The steady input service is hidden in this trace. Direct delivery saves traffic, yet may add a costly snapshot or a new capacity-one dependency. |
| AIV PIPE_V | Both lanes execute four batches of 64 E8 queries. Canonicalization uses 28 exchanges. MIPS walks 64 channels under a register-vector loop. Rank passes reload and update shared UB state. | Reduce distinct scores, then address rank-state traffic and VF boundaries. Do not count two concurrent vector ALUs on a single AIV. |
| AIV MTE3 | Per lane and strip, one 512 B label DMA plus one 32 B sigma DMA after the compute-ready event. For strips 2–6 they retire 459–671 and 513–673 ticks after the last label VF. The last paired labels finish at 127,976 and the last sigma at 128,035. | Keep separate output slots and wait for both DMAs before reuse or diagnostics. If SSBUF is added, charge its MTE3 queue occupancy too. |
| Scalar | N8 has 566 AIC and 9,830 per-AIV records tagged SCALAR. The trace also has 47 AIC and 118 per-AIV conditional jumps across the launch. These counts include setup, scheduling and teardown. | Remove runtime parity, phase, descriptor construction and loop-carried VF parameter updates where possible. Retain GM view progression, guards, status and required joins. Counts do not establish scalar busy ticks. |

### Two distinct sources of Fixpipe delay

1. **Unrelated MTE2 work before first use.** [Cube schedule, lines 44–65](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/source/e8_rot_cube.h#L44-L65) sets `MTE2_FIX(ring)` even for a fresh GM slot. `Input(t+2)` is ahead of that signal on MTE2. For Fix0, the `M_FIX` and `MTE2_FIX` waits retire at 8,680 and 8,882, separated by 202 ticks. For Fix2, the waits retire at 10,233 and 11,591, separated by 1,358 ticks. The latter follows raw4 retirement by one tick. These are observed dependency separations. They give no guarantee of an equal end-to-end gain. A GM control can specialize first use. The direct path drops this bridge and gates Fix on C-ready and actual landing ownership.
2. **Reused GM slots.** For Fix4/5/6/7, `max(0, second ACK wait retirement − max(last MMAD retirement, preceding ready publication))` gives 0 / 0 / 17,982 / 13,498 ticks. Fix6 and Fix7 use ACK times 33,027 and 47,413 against prerequisites 15,045 and 33,915. The AIC finishes the last publication at 48,282 and joins the last returns at 100,591. Meanwhile the AIVs continue processing. Subtracting these waits from 126,003 would double-count concurrent work.

The return depends on **when the next AIV DMA can be issued**. [QuerySoA0](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/source/e8_vector_rotation.h#L42-L66) retires at 15,552 / 15,687. The input slot is dead then, yet `V_MTE2(0)` returns at 31,765 / 31,977, after the last label VF. Strip 2 DMA first attempts issue at 32,071 / 32,283. An early input credit helps a GM control only if the schedule also moves the next load ahead of search. For direct delivery release the landing immediately after its last read retires, independent of output and rank state.

## Local events, vector-to-scalar joins and bank pressure

**No observed HardEvent ID collision.** I replayed SET/WAIT retirements by `(core, producer, consumer, ID)`, sorting by tick and dynamic instruction ID for ties. N8 has 130 matched pairs on AIC and 486 per AIV. Every local marking remains in 0…1 and ends empty. This checks the observed trace. Other interleavings still require a marked-graph proof.

| Ownership | Event IDs and direction in Wave 6 |
|---|---|
| L1 raw and L0A | `MTE1_MTE2 ↔ MTE2_MTE1` and `M_MTE1 ↔ MTE1_M`, IDs 0/1 by strip |
| L0B | `M_MTE1 ↔ MTE1_M`, IDs 2/3 by N-panel parity |
| L0C and old GM bridge | `FIX_M ↔ M_FIX` IDs 0/1, `MTE2_FIX` IDs 0–3, final `FIX_S` and `MTE2_S` ID 3 |
| AIV | Input `V_MTE2 ↔ MTE2_V` IDs 0/1, table `MTE2_V` ID 2, output `MTE3_V ↔ V_MTE3` IDs 0/1, `V_S` and terminal `MTE3_S` ID 3 |

The 88 source `asc_vf_call` invocations per AIV per strip lower to 64 SIMD commands. BiSheng merges four divide calls per row at [vector ISA 0x4c00](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/evidence/vector.isa#L4786). Each AIV retires 512 `VF`, **zero `VF_SIMT`**, 448 `V_S(3)` pairs and 448 UB `DSB #2` at N8. The 90 compiler resource records are a separate static count. Four joins follow normalization phases and 13 follow the VFs in each of four search batches. AIV0's first `V_S` wait at relative PC `0x1588` attempts issue at 3,117 and retires at 12,008 alongside its SET. The interval includes the first input wait and sum computation. The scalar issue dependency is real even when SET and WAIT retire on the same tick.

Keep all required visibility and completion edges. Fuse register-resident SIMD operations only where intermediate UB dependencies disappear, then recheck spills and emitted ordering. The current [rank code, lines 149–218](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/source/e8_fullorbit_simd.h#L149-L218) carries rank, multiplicity and sign state through eight VFs per batch. A verified inverse-label lookup could replace that recurrence. Preserve native sqrt, reciprocal, two fused residual operations and signed-zero behavior. A SIMT variant must keep protective fences around the VF, explicit scalar retirement where required and `V_MTE3` before DMA. If the required protection demands a hot ALL barrier, retain the SIMD implementation. The profile's 64-cycle switch estimate contributes zero to this SIMD-only baseline.

Per AIV, [layout](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/source/e8_wave5_vector_layout.h#L4-L36) and [entry](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/source/tests/sim/kernel/e8_pipeline.cpp#L10-L29) give 70,912 dynamic B with live end 70,176. Query starts 8,256 and 16,480 have bank groups 2/3. Outputs 60,704 and 61,280 have groups 1/3. The 8,224 and 576 B strides already include 32 B slack. A new 8,192 B rotation-only landing fits at zero. A larger score landing at zero would overlap the current query, requiring a new layout.

The group function is `floor(byte/32) % 8`, with bank number increased by 8 in the second 128 KiB half. Within a batch, prototype axes are 256 B apart, and [the MIPS ISA at 0x56a8–0x56c8](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/evidence/vector.isa#L5476-L5485) loads the same channel from those planes. The SoA transpose scatters to axes 1,024 B apart. Both patterns revisit one group for equal offsets. This identifies conflict risk, without a measured bank-stall count. Test 288 B private prototype pitch and 1,056 B private SoA pitch, or avoid the transpose via register layout. Recompute all dependent offsets. Keep mandated Cube fractals and Fix bursts contiguous. Every full 256 B vector touches all eight groups.

## Schedule changes and cost model inputs

The [AIC](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/source/e8_rot_cube.h#L8-L69) already specializes slots and panels. Its strip loop still branches on parity, computes `strip % 4`, predicates the next raw load and previous Fix, and primes both outer slots for one strip. [Cube ISA](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/evidence/cube.isa) shows parity selection at 0x35c–0x368, ring masking at 0x464 and 0x5e8, and a shifted GM offset at 0x4a0. The [AIV](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/source/tests/sim/kernel/e8_pipeline.cpp#L31-L160) has a single-strip path and two-phase loop, with an even-only multi-strip tail. The entry guard admits 1/4/8 only. Simply relaxing it for odd sizes would overfetch. DMA, compute and flags often share schedule bodies. Some VF leaves also own local memory barriers.

- Guard all three roles before device initialization, including the empty workload and logical block range. For one strip activate only outer slot 0. Both B halves still serve its four panels.
- Separate typed layout and GM views from pure `CopyInMicro`, `ComputeMicro`, `CopyOutMicro`. Keep flags, waits, barriers and last-reader retirement in the schedule or VF scheduling wrapper. Keep scalar work to dispatch and addresses. Specialize row, vector, batch, slot and descriptor constants. Avoid tensor-data loops on scalar.
- Prime exactly the live backward credits. Issue cold tables, raw0 and valid raw1 early. Overlap the initial both-AIV Mode 2 rendezvous with independent work and consume it before any broadcast. Use two explicit steady phases, `Phase<0>` then `Phase<1>`, with dependencies for future raw, current compute and previous output. Retire the last two stores with their intervening compute on even tails. For odd tails issue one final guarded refill and extra phase first. Drain primed credits once, all ready edges to zero, then join the affected engines before status.
- Preserve full-M FP32 `DUAL_DST_SPLIT_M` to local byte 0 in both UBs. Use a single shared landing generation across rotation and scores. The AIVs must snapshot or finish using each payload before returning both credits. Prequeue independent AIC work before default scalar waits. Stage canonical queries in disjoint SSBUF halves with a separate MTE3 retirement edge and release L1 after MTE1's last read. Review the [earlier direct-path ISA](../e8_pipeline_evolution_20261210/reviews/slot01/wave3/burst/REVIEW.md#L13-L17) for a smaller shape. Verify the new strides and lowering separately. Zero GM reuse waits still leaves possible landing backpressure.

**Transfer budget.** Per strip, raw 8,192 + Fix-to-GM 16,384 + two input reads 16,384 + labels 1,024 + sigma 64 = **42,048 GM payload bytes**. Direct delivery reduces this to **9,280 B**, saving **32,768 B** before cold tables, diagnostics or cache effects. This counts logical DMA payload. AIC L1/L0A/L0B/L0C occupancy is 148,480 / 16,384 / 65,536 / 32,768 B. L0B is full. For projection, reload its small invariant matrix from L1 into a released B half through the same B free/ready cycle. Preserve separate A/C ownership and check any physical K padding.

| Profile service scenario | Arithmetic | Cycles |
|---|---|---:|
| Cold Pi, four commands | 4 × (200 + 32,768/128) | 1,824 |
| Raw MTE2 | 200 + 8,192/128 | 264 |
| MTE1, A once and B four times | 5 × 20 + 139,264/128 | 1,188 |
| Rotation MMAD | 4 × (16 + 1 + 16×256×64/4,096) | 324 |
| Full FP32 rotation Fix | 80 + 16,384/128 | 208 |
| Old AIV MTE2 per leg | 200 + 8,192/128 | 264 |
| Two output DMAs per leg, 512 B modeled minimum each | 2 × (150 + 512/128) | 308 |

These are serialized per-engine service estimates for Max-Plus inputs. Independent engines overlap. The profile assumes 128 B/cycle transfers and 30 cycles per sync handoff. Its vector aggregate estimate is 512 B/cycle with 256 B registers. Use the requested 256 B/cycle per native SIMD stream, and check total shared UB demand against the 512 B/cycle estimate. The profile does not calibrate SSBUF writes, direct Fix service or every flag latency. Never equate these cycles to observed CAModel ticks or silicon time.

## Reproduction and verification

The [trace map](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/FRAME_TRACE_MAP.json) binds ELF `4b31e53e…4ee6` to both checked ISA hashes. In `CASE8_FRAME_METRICS.json.trace_directory` on WSL, use `core0.{cubecore0,veccore0,veccore1}.instr_log.dump`. Match retiring VF `addr` minus the lane's entry PC to its symbol in `evidence/vector.isa`, then partition in retirement order at each NormalizeSum through the fourth LabelVF. Verify the last label VF against each JSON frame. Pair CCU issue attempts and pops by PC and dynamic ID. For the ten sampled intervals the summed VF durations are 124,642 ticks and the total span is 132,740. For duplicate scores compare numeric tuples of scaled weights, q2 weights, bias and metadata from [the frozen fixtures](../e8_pipeline_evolution_20261210/wave6/slot-02/rot-hybrid-host-v1/fixtures). Only 20 distinct tuples remain after preserving the earliest physical channel on ties. Both 26 and 27 must survive. All 4,096 reference channel IDs belong to the retained set. A 20-way SIMD control isolates the cost of the new Cube exchange.

Canonical rules below refer to `C:/ascend-kernel-skills/<skill>/SKILL.md`. The hardware assumptions come from `C:/PipeSim/ASCEND_950_ARCHITECTURE.md` lines 20–28, 37–64, 78–94 and `profiles/ascend950pr.json` lines 10–23, 43–127, 148–218.

| Source | Check before a new measurement |
|---|---|
| `ascend-software-pipeline-architecture` 13–63, 69–89 and `ascend-pipelined-kernel-and-fast-verify` 40–119 | Host-check every edge, alias and generation at 0/1/2/3/4/5/8. Keep local IDs 0–5, separate cross-core counters, no duplicate SET, no missing prime or residual credits, no inter-wave reset. |
| `ascend-mix-aic-aiv-dualdst` 12–44 and `ascend-950pr-vector-simd` 8–20, `references/vector-contract.md` 97–110 | Verify split rows and typed layouts, 32 B DMA base/size, +32 B skew, bank operands, 256 B final read pad and role-specific 128 B GM records under dcci. |
| `ascend-351x-simt-simd-hybrid` 21–35 and `ascend-950pr-simt-dynamic-ub` 26–52, 107–174 | One local dynamic allocator with matching host byte count. No TPipe/TBuf overlay. Keep static + dynamic ≤221,184 B per AIV, 8 KiB reserve and ≥32 KiB cache. Guard all VF pointers against error 341. |
| `ascend-hardware-free-sparse-verification` 92–121, 140–193 | Isolate `tests/sim/kernel/`, self-audit the oracle, compare active outputs against frozen quantized BF16 reconstruction under both the row cosine and one-quantum gates, and check 0x5A elsewhere. Inspect strict compile, ISA and spill evidence before watchdog-bounded 1/2/4/8. Defer the heavy ladder. |

This audit reads archived CAModel evidence and calculates design inputs. It launches no new kernel or simulation.
