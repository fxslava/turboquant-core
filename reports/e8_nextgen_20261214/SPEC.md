# E8 next generation · Cube rotation and compact score projection

**Research decision · 14 December 2026**

Ascend 950PR · dav-3510 · CANN 9.2.1 · one MIX_AIC_1_2 triplet · full 16-row strips

**Keep WHT on the AIC. Send 16 distinct score columns through one native FP32 Cube projection. Compute four trivial columns on each AIV and replace eight dependent rank passes with an exact 12 KiB lookup.** Compare this with an otherwise matched 20-column SIMD search using direct rotation delivery. The comparison answers whether the extra traffic for the second GEMM pays for itself.

[Track 1 · Cross-core synchronization](TRACK1_SYNC.md) · [Track 2 · Pipe audit](TRACK2_PIPES.md) · [Four-strip schedule](schedule.svg) · [Host arithmetic](projection.json) · [Event replay](schedule.json) · [Max-plus inputs and results](cpm.json)

The deliverable is a design and host study. No Coder, build, CAModel or hardware run was started. No kernel, frozen fixture, baseline report or integration path was changed. The new schedule has no GM ring. Its single physical landing still requires ownership waits. The predicted benefit depends on hiding these waits behind useful AIV work.

## 1. What determines the decision

- **Measurement to beat.** The [Wave 6 primary receipts](../e8_pipeline_evolution_20261210/wave6/FINAL_RESULTS.json) give 29,433 / 73,222 / 126,003 active ticks at 1/4/8 strips. At eight strips the total is 130,823. Compare the marginal `(T8−T4)/4 = 13,195.25` under the same one-triplet workload. The one-strip result, the mean 15,750.375 and the marginal have different meanings. Cosine 1.0 is against reconstructed rows of the **frozen quantized reference**. One FP32 sigma differed by −1 ULP. This is bounded CAModel evidence.
- **Do useful work on the critical path.** [CASE8](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/CASE8_GANTT.png) shows 17,982 and 13,498 ticks of producer credit gaps at Fix6/7. Both publications beat the matching reads. The two AIVs retire their final label VFs about 13,274 ticks apart per successive strip in the interior. Search costs 4,512.8 and label initialization, rank and pack cost 3,745.2 of those ticks per lane. Neither summing lanes nor subtracting 31,480 from T8 estimates a speedup.
- **Keep what already works.** [Wave 6](../e8_pipeline_evolution_20261210/wave6/FINAL_REPORT.md) already streams one whole FP32 rotation per strip, double-buffers L0A/B/C, loads Pi once, and uses SIMD throughout. The observed HardEvents balance. No SIMT switch penalty belongs in this baseline. The measured exchange was Mode 4 through GM, so the 16,237.75-tick cold excess gives no estimate of Mode 2 startup cost.
- **What changes.** Remove the S4 GM store, two GM reads and the unconditional MTE2→FIX dependency. Replace the first-use dependency with actual C-ready and landing credits. Use the same two AIVs to prepare, select and encode their own rows. The [older asymmetric full-score experiment](../e8_pipeline_evolution_20261210/wave6/slot-01/strip-ring-v2/COMPLETE_FRAME_REPORT.md) cost 28,787.75 marginal ticks. This proposal never writes a GM score matrix.

## 2. Math and precision

### Rotation R, canonical query Q and projection P

One strip has 16 × 256 BF16 values, 512 E8 blocks, 512 uint16 labels and 16 FP32 sigmas. AIV `a∈{0,1}` owns rows `8a…8a+7`. Keep the [basis, table and orientation](../e8_pipeline_evolution_20261210/wave6/slot-02/rot-hybrid-host-v1/ROTATION_TABLE_CONTRACT.json) and [full-orbit label contract](../e8_pipeline_evolution_20261210/wave5/slot-02/full-orbit-host/CODEC_CONTRACT.json).

1. **R on Cube only.** `R = X Πᵀ`, with `Πᵀ = rotate(I)`, entries ±1 and `ΠΠᵀ=256I`. Use BF16 inputs, FP32 accumulation, one L0A load and four independent M16 K256 N64 products per strip. Initialize each disjoint C quadrant. Deliver the entire unscaled FP32 result once. No AIV butterfly, recomputation or extra scale.
2. **Q on PIPE_V.** For each row form `z=R/16`, `σ=sqrt(sum(z²)/256)`, replace zero σ by one, and normalize `x=z/σ`. Preserve the Wave 6 reduction order, native sqrt, reciprocal, two fused residual operations, finite guards and signed zero. Apply the 1/16 factor once to each use of the unscaled rotation. For each block, stable-sort by descending magnitude using strict exchanges. Save original axes and signs (`x<0` only). Let `u=abs(sorted x)` with its eighth coordinate multiplied by the product of the eight signs. Retain the first two magnitudes and all restoration information per parity. Normalization, sorting, sign parity and argmax are data-dependent. A fixed matrix multiplied into Π cannot implement them.
3. **Project on Cube.** For frozen doubled coordinates `q2_j`, stored scaled weights `p_j=FP32((q2_j/2)·gain_j)` and frozen bias `b_j=−pairSum(p_j²)/2`, maximize `u·p_j+b_j`. Exact tuple deduplication over weights, q2, bias and metadata leaves 20 classes from 64 physical columns. Keep the lowest original ID in every class, including the origin. Preserve **both 26 and 27**. Form the **512×8 FP32** canonical matrix ordered by lane then local query. Multiply by **8×16 FP32** weights for IDs `4,8,10,12,14,16,20,22,24,26,27,28,30,32,34,36`. Use native F32→F32 MMAD, HF32 disabled. Add the frozen biases on SIMD after the split. No inline Fixpipe arithmetic.
4. **Select on both AIVs.** The other IDs `0,2,6,18` have no support outside the first two axes. Form their scores as `u0·p0j + u1·p1j + b_j` using stored FP32 weights. For all 20 compare score then smaller original ID. A strict update in original order implements this tie rule. Map the compact index to the original channel and its q2 row. Restore signs and permutation as in the [SIMD reference](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/source/e8_fullorbit_simd.h). In particular the last sorted coordinate uses signed q2 times input sign times parity. Different FP32 summation orders can move a boundary. No recovery queue, exhaustive tail or revised codebook is assumed.

### Exact lookup for the label tail

[projection.py](projection.py) constructs a table from the frozen book and verifies every label, including the orbit with 420 distinct magnitude permutations. For original-axis doubled integer coordinates `v_i`, let `m_i=abs(v_i)`, `odd=m_0&1`, `key=Σ((m_i>>1) << (2i))`. Every magnitude is 0…6 and all share parity. Set `row=(key>>8)+256·odd` and `lo=key&255`.

- The book has 1,371 distinct magnitude vectors across 120 active rows. In decreasing row population with ascending row tie-break, place each low-byte set at the first collision-free displacement. Store the first label of each magnitude vector in `base[off[row]+lo]`. Maximum index 2,248. Use 512 displacement words and 2,304 base words. Unused bases have the invalid sentinel 0xffffffff.
- Make eight-bit masks for nonzero magnitude and negative sign. Suppress the axis 7 sign for odd coordinates. For each four-axis half look up `nib[16·nonzero+negative]`. Each word contains compact sign bits in the low nibble and `2^popcount(nonzero)` above it. For words L,H, add `(L&15)+(H&15)·(L>>4)` to the base. This implements the original sign order, including zeros. Pack the resulting label only after the range check in the oracle.
- The three uint32 tables cost **12,288 B**. Use native unrolled integer SIMD, two independent nibble gathers alongside displacement then base, no per-element scalar operation. Domain is valid restored E8 points only. Exhaustive inversion proves the codec mapping for this book. It does not prove a floating-point winner. Four 64-query batches reuse one scratch area sequentially.

### Host evidence and the acceptance rule

Keep minimum reconstructed-row cosine **≥0.995** as the primary gate. I operationalized the requested `2⁻⁷` quantum as a second limit on **worst row relative L2 ≤1/128** against BF16-rounded quantized reconstruction. A zero reference row requires a zero candidate. This conservative interpretation catches magnitude changes invisible to cosine. Report BF16 representable steps, sigma drift, label deltas and raw quality separately. Do not equate cosine deficit to a component ULP. Every approximation faces the same gates.

[Host results](projection.json) use the frozen regular data and regenerate the 88 historical rows, 67 fresh rows and 5,120 stress rows in memory. Fresh and stress share the generator seeded 202612115 in that order. The staged reference reproduces the regular channels, labels, sigmas and reconstruction. A dense FP32 rotation proxy and native host FP32 divide model the candidate. Projection uses pair-tree, serial and matrix-multiply FP32 accumulation proxies. Host FP64 is used for metric reductions only. The device uses no emulated binary64 or bitwise division/square-root loops.

| Set | E8 blocks | FP32 projection label changes, all three orders | BF16 reconstruction changes | FP32 sigma differences |
|---|---:|---:|---:|---:|
| Regular | 4,096 | 0 | 0 | 1 |
| Historical | 2,816 | 0 | 0 | 2 |
| Fresh | 2,144 | 0 | 0 | 0 |
| Stress | 163,840 | 0 | 0 | 19 |

The FP32 variant reached minimum cosine 1.0 to displayed precision and zero relative L2 on these sets. Using one BF16 query with exact half-integer unscaled coefficients and post-gain changed 15 regular labels, minimum cosine 0.990142. With `hi=BF16(u)`, `lo=BF16(u−hi)` and duplicated unscaled coefficients, the regular set passed. Stress blocks 95,991 and 117,339 changed in all three orders. Minimum cosine 0.996282 passed, worst relative L2 **0.086225** failed. Exclude both reduced variants. These host checks do not establish device precision, behavior on arbitrary boundary inputs or the lowering of the refined divide.


## 3. Transport and storage contract

**Single physical landing.** AIC describes full M for `DUAL_DST_SPLIT_M`, targeting local byte 0 in each isolated AIV. Use FP32 NZ→ND, one matrix, unit flag disabled. R is M16 N256, source stride 16 C0 units, destination pitch 256 elements, 8,192 B per AIV. P is M512 N16, source stride 512 C0 units, destination pitch 16 elements, 16,384 B per AIV. R and P share the same 16 KiB landing in time. Keep columns contiguous. Do not select a second physical address for odd strips. A single FIX per payload amortizes setup. See local `C:/PipeSim/docs/ascendc_api/SIMD-API/basic_api/cube_compute_ISASI/` under `cube_compute_store/Fixpipe_L0CToUB.md` lines 109–118 and `cube_store_key_features/l0c_buffer_to_ub_dual_target_mode.md`.

**Reverse path.** AIV `a` preformats Q as 256×8 FP32, 16×8 fractals with a single K plane. One MTE3 SSBuffer transfer per AIV writes 8,192 B to `L1Q[s]+8192a` using block count 1, block length 256 units of 32 B, both gaps zero. This builds one contiguous NZ operand. Require `ENABLE_CV_COMM_VIA_SSBUF=1`, `KFC_C310_SSBUF==1`, the native UB→L1 instruction, disjoint destinations, both writers complete before MTE1 and no extra flags. Avoid the ND2NZ helper with hidden allocation and synchronization. The [pinned path](../e8_pipeline_evolution_20261210/coder_cube/wave2/SSBUF_BINDING.json) and [smaller reviewed implementation](../e8_pipeline_evolution_20261210/wave4/slot-02/repair-v3/candidate-source/tests/sim/kernel/e8_pipeline.cpp) support this choice. Verify the new size and F32 layout independently. The [CANN 9.2 build guide](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/programug/Ascendcopdevg/docs/en/guide/programming_guide/compilation_and_execution/operator_compilation/ai_core_operator_compilation.md) also identifies the SSBuffer path.

**Binding risk.** The profile gives FP32 K0=8. Local `cube_compute_TensorAPI/cube_compute_load/Copy_L1ToL0{A,B}.md` lines 38–47 give b32 shapes 16×8 and 8×16. Use preformatted ZN→ZN B, never the b32 transpose requiring K aligned to 16. Verify unrounded F32 MMAD with `SetHF32Mode(DISABLE)`, actual operand footprints, 512-B ZN ordering, SSBuffer offsets, split row identities and completion at both UBs. The general `cube_compute_TensorAPI/mmad_compute/Mmad.md` tail warning at lines 164–173 makes this a real ISA gate. If K8 needs physical padding, stop this layout. A K16 revision needs two K planes interleaved by lane, explicit zeros and 32 KiB per A slot. It cannot coexist with the stated separate rotation slots in L0A. Use the direct-rotation SIMD20 control pending a separately verified redesign.

### SRAM allocation in bytes

Use `template<unsigned Slot>` for all 0/1 slots. [cpm.py](cpm.py) computes the layout and [cpm.json](cpm.json) records every starting bank group. Enforce 32 B DMA base/size with 64-bit GM progression. Prefer 512 B aligned GM allocation bases. UB and L1 data slots add 32 B after the aligned payload. Require `stride % 256 != 0`. L0 operands retain 512 B alignment, C 1,024 B. Their fractal alignment precludes applying UB skew to L0.

| AIC storage | Byte allocation | Ownership |
|---|---|---|
| L1, 181,248 / 524,288 | Pi 0…131071, P weights at 131104 for 512 B, raw at 131648 + 8224s, Q at 148096 + 16416s | Pi and weights resident for launch. Free raw and Q after MTE1 reads. |
| L0A, 49,152 / 65,536 | R at 8192s, Q at 16384 + 16384s | R held for four MMADs, Q for one. |
| L0B, 65,536 / 65,536 | R panel b at 32768b, b=0,1. P uses first 512 B of half s. | Borrow only after prior M releases that half. Reload P weights from L1. Next R must reacquire. |
| L0C, 98,304 / 262,144 | R at 16384s, P at 32768 + 32768s | Separate pairs. Return only after corresponding FIX reads. |

| Per AIV | Base | Payload | Slots × stride | Starting groups |
|---|---:|---:|---:|---|
| Landing R or P | 0 | 16,384 | 1 | 0 |
| Rotation snapshots | 16,416 | 8,192 | 2 × 8,224 | 1, 2 |
| Normalized SoA | 32,864 | 8,192 | 1 | 3 |
| Packed Q | 41,088 | 8,192 | 2 × 8,224 | 4, 5 |
| Axis and sign words | 57,536 | 8,192 | 2 × 8,224 | 6, 7 |
| Two largest magnitudes | 73,984 | 2,048 | 2 × 2,080 | 0, 1 |
| Labels and sigma at +512 | 78,144 | 544 | 2 × 576 | 2, 4 |
| Norm, reciprocal, local status | 79,296 / 79,584 / 79,872 | 256 each | 1 each | 6, 7, 0 |
| Compact winner, restored coordinates | 80,160 / 81,216 | 1,024 / 2,048 | 1 each | 1, 2 |
| Constants and rank tables | 83,296 | 13,312 | 1 | 3 |

One function-local `LocalMemAllocator` arena of **97,280 dynamic bytes per AIV**, using byte elements and the same byte count at launch. Live end 96,608 exclusive. Leave at least 256 B addressable read pad. No TPipe, TBuf, second allocator or undeclared VF pointers. With static zero, 8,192 B reserve and capped 131,072 B DataCache, the 32 KiB cache floor holds. Validate the actual launch wrapper and compiler reserve. A SIMT pointer outside the dynamic region risks error 341.

Bank group is `(byte/32)%8` with integer division. These views stay below the 128 KiB bank-half boundary. A 64 B P row advances two groups, revisiting after four rows. Load four contiguous rows per 256 B register and permute or reduce within registers, preserving lower-ID ties. Avoid a 64-way fixed-column gather. A 1,024 B SoA axis pitch still aliases equal offsets. Check scatter ordering and test in-register transpose or re-budget 1,056 B private pitch if needed. A shifted slot base cannot prove conflict-free execution.

### ABI and byte ledger

Preserve the sim signature of seven pointers and four uint32s, one logical triplet, complete rows and `panelCount=64` for the frozen input format. The **sim-only reserved pointer changes semantics** from 65,536 B writable scratch to a guarded read-only 13,824 B derived blob. The host generates it before timing. `projection.py::pack_aux` specifies the offsets, bytes and digest. First 512 B are the AIC weight panel. Each AIV loads the remaining 13,312 B once, consisting of 1,024 B compact coordinates, biases, ID map and simple weights, followed by the three rank tables. Keep original input, table and metadata immutable. Issue no DMA for unused metadata. Check all guards and read-only copies. The SIMD20 control can load original FP32 weights separately and omit Q/P traffic. Account for its actual cold bytes separately.

| Logical payload | Wave 6 | Dual GEMM |
|---|---:|---:|
| Cold GM, Pi plus projection and AIV tables | 143,872 | 158,208 |
| Per-strip GM raw + labels + sigma | 9,280 | 9,280 |
| Per-strip GM rotation write + reads | 32,768 | 0 |
| Eight strips including cold, excluding diagnostics | 480,256 | 232,448 |
| Direct inter-core per strip, R + Q + P | 0 | 16,384 + 16,384 + 32,768 |

The 32,768 B/strip GM saving is 77.93% of recurring logical bytes. Cold GM grows by 14,336 B. P costs one quarter of a full 512×64 FP32 score transfer. Direct SIMD20 needs only R across cores, making it a meaningful competitor. No DRAM, cache-hit or bandwidth win follows from byte counts alone.

## 4. Executable ordering contract for a future kernel

**Layers.** Typed layout and GM view helpers own addresses. Pure `CopyInMicro` handles Pi, weights, raw and operand moves, `ComputeMicro` handles a single native MMAD or register operation group, `CopyOutMicro` handles a single FIX, SSBuffer or GM move. Micro bodies contain zero flags, waits, barriers or status writes. The schedule, including VF scheduling wrappers, owns all inter-pipe, local memory and cross-core ordering. Unroll panels, rows, vectors, four batches, eight axes, score comparisons and ring phase with templates. Scalar dispatches, advances GM base views by a constant period, handles guards and emits diagnostics. No scalar data computation, hot per-strip modulo, runtime descriptor building or group loop.

**Mode 2** uses [Track 1's protocol](TRACK1_SYNC.md). Both AIVs SET BOOT 8 on V after reservation. AIC consumes the default scalar wait once after queuing independent R0 work, before **any** broadcast or FIX to UB. READY 9 goes from FIX to both AIV default waits. Both V legs SET FREE 10 after their last read. AIC uses one FIX wait per reuse and one terminal wait on that same FIFO. Q_READY 2+s goes from both MTE3s to one MTE1 wait. Q_FREE 4+s goes from MTE1 to both AIV default waits. Prime Q_FREE after BOOT and return it after Q has been read. Use the pinned scalar WAIT lowering and verify explicit MTE1/FIX waits. No Mode 3 or Mode 4 reset. Do not mix with SyncAll or high-level Matmul.

| Resource | Local free → ready events | IDs and exact lifetime |
|---|---|---|
| Raw L1 | MTE1_MTE2 → MTE2_MTE1 | s. Release on A capture. |
| L0A | M_MTE1 → MTE1_M | R uses s, P uses 4+s. Release at final MMAD. |
| L0B | M_MTE1 → MTE1_M | 2+b, including P with b=s. Release after that panel. |
| L0C | FIX_M → M_FIX | R uses s, P uses 4+s. M waits before writing, FIX waits before reading. |
| AIV egress, Q pack | MTE3_V → V_MTE3 | s for output through both DMAs, 2+s through Q copy. |
| AIV tables and visibility | MTE2_V, V_S | 2 once, 3 reused only after matching wait. Preserve targeted UB visibility. |

1. **Entry and prologue.** Both roles use a common host-tested logical guard, including N=0, shape and block bounds before `InitSocState()`, address formation and priming. Only AIV calls `GetSubBlockIdx()`. Prime local backward credits for D=min(2,N) outer slots and both B halves for any nonempty strip. Load Pi and weights ahead of raw on the same MTE2 FIFO. Load raw0 and valid raw1. Capture R0 A once, alternate panel B0/B1/B0/B1 with matching ready/free for each use. Queue raw(t+2) when valid after A capture frees its L1 slot. Overlap BOOT with the AIC setup and disjoint AIV table loads. Publish R0 after BOOT and R0 MMAD retirement. N=1 has only outer slot 0, one Q send, P0 and the exact slot-0 drain. For N≥2 publish R0, R1 in order.
2. **Steady period.** For even base j with j+3<N issue `Phase<0>(j) = P_j, R_(j+2)` then `Phase<1>(j) = P_(j+1), R_(j+3)`. Advance j by two. This is a fixed publication order across all roles. Queue independent MTE2, MTE1 and M work as soon as its storage is free, subject to the issue order in [check_schedule.py](check_schedule.py). A waiting FIX must never precede its own credit producer on the same queue.
3. **Epilogue.** Even N≥2 ends with P_j, P_(j+1). Odd N≥3 ends with P_j, R_(j+2), P_(j+1), P_(j+2). Specialize the last refill and suppress out-of-range prefetch. Equivalent regrouping in Track 1 produces the same stream. Drain all and only primed free edges and consume every forward edge. AIC consumes final FREE on FIX, routes the completed MTE1 drain via MTE1_M(0) then M_S(5), and joins MTE2_S(5) and FIX_S(5). AIVs drain Q_FREE and local returns, V_S(5) and MTE3_S(5). Write diagnostics into separate 128 B aligned records at 0/128/256 and dcci only the owning line. No wave-to-wave reinitialization.

**Per payload.** On R, snapshot the landing bit-preservingly then immediately return FREE, normalize, acquire the old output credit just before sigma pack and acquire the packed slot before its first write. Keep parity-local permutation and top two magnitudes through selection and restore. Publish Q before the next dependent wait. On P, finish all score reads and retain winners before FREE. Restore and encode while the next FIX proceeds. Use one 512 B label and one 32 B sigma store per lane. The singleton SoA, channel and coordinate scratch have serial V lifetimes. No hot `DataSyncBarrier<ALL>()`. Keep V_S and UB fences at materialized VF boundaries and `V_MTE3` before output or query copies. The design has no SIMT. Any future SIMT ablation must preserve both protective fences, required scalar joins and completion edges. If that requires an ALL drain inside the loop, exclude that ablation. SIMD and SIMT cannot overlap on one AIV.

**Host proof.** [Schedule replay](schedule.json) checks N=0…8. Each asynchronous action has a scalar dispatch and engine FIFO predecessor. Scalar waits block subsequent dispatch. Match every producer and consumer by route, ID and generation, including both legs of a quorum. Topologically sort without injecting artificial reuse edges. Require reachability from the previous WAIT to every next SET, from each protected use to its overwrite, and from all final queues to the role end. At N=8 the graph has 3,620 nodes, 627 reuse checks and 386 ownership checks. Duplicate prime, missing Q_FREE and early landing return controls all fail. This complements Track 1's separate interleaving study. Neither checks finite queues, exact ISA or memory visibility.

## 5. Max-plus critical path

**Two unit systems.** The trace measures CAModel ticks. The graph below computes hypothetical cycles from the profile and stated work budgets. No conversion between them is established. In particular **6,678 is not a prediction of 6,678 active ticks**. No candidate speedup is measured.

![Analytical four-strip schedule, with hatched intervals for producer credit gaps](schedule.svg)

### Graph and weights

For operation v, `start(v)=max(finish(previous on same engine), max_u(finish(u)+handoff(u,v)))`, `finish(v)=start(v)+service(v)`. Missing predecessors contribute zero. [cpm.py](cpm.py) unrolls the finite graph, retains the maximizing predecessor and reports the full four-strip event list and path. Model one FIFO per engine and separate lanes. Saturated service is serialized per FIFO. Independent engines can overlap. Within a strip the four MMADs share M and B ping-pong, each panel waits for A, B and reusable C. No product reduction across N panels.

- For payload k, `endFIX[k]=max(endM[k]+h,endFIX[k−1],free[k−1])+fixBytesCost[k]`. Seed the free predecessor with the later BOOT leg plus h. `free[k]=max_a(endLastLandingRead[k,a])+h`. On R the last read is the snapshot. On P it is the entire selection. The following codec can overlap FIX.
- Q starts on each MTE3 after pack and the corresponding Q_FREE. MTE1 reads Q after **both** sends plus h and its own FIFO predecessor. Q_FREE returns at capture. Each packed slot separately waits for MTE3 retirement. The output slot only blocks sigma pack and later writes. Final cost includes the slower output leg and the terminal landing release plus modeled joins.
- `h=30` from the profile for a modeled dependency handoff. Directly connected work on one FIFO has zero edge cost. Model serialized transfer service as `base+ceil(max(bytes,minBurst)/128)`. The MTE3 minimum is a pricing rule, never permission to overwrite 512 B for a 32 B store. Use the FIX channel for both destinations. There is **no** calibrated reverse SSBuffer channel. Charge the MTE3 proxy per lane, `150+8192/128=214`. Test 854 separately.
- Cube service per issue is `16+1+ceil(MKN/rate)` at 4,096 BF16 or 1,024 FP32 MAC/cycle. Cold AIC Pi and projection weight are 1,824+204 cycles. One AIV constant load is 304 cycles. The model assumes parallel lane bandwidths and no GM congestion. Profile register width is 256 B, vector throughput 512 B/cycle, shared UB estimate 512 B/cycle. Use the requested **256 B/cycle per stream**. A conservative uncalibrated V budget is one 256 B register operation per cycle plus 8+4 per modeled VF, 4 scalar dispatch cycles per VF and 30 per targeted join. Doubling the register term stresses gather, bank and dependency costs. No separate 64-cycle SIMT switch is charged.
- This is a coarse critical-path model. The scalar issue graph checks order separately. Queue admission delays, DSB execution details, arbitrary alias stalls, extra controller work, status flushes and runtime launch overhead have no calibrated costs here. Hardware pipeline latency is not generally a dispatch interval. The 4-cycle charge is an explicit scenario. Replace the assumed V counts and latencies with emitted instructions and trace durations before any performance conclusion.

| Per-strip resource | Assumed service in cycles |
|---|---:|
| AIC MTE2, raw | 264 |
| AIC MTE1, R then Q and borrowed projection B | 1,188 + 148 + 24 = 1,360 |
| Cube, R and P | 4 × 81 + 81 = 405 |
| FIX, R and P | 208 + 336 = 544 |
| AIV MTE3, Q then labels and sigma, each lane | 214 + 154 + 154 = 522 |
| Each AIV V, snapshot / normalize / pack and canonicalize / select / restore and lookup | 110 + 2,234 + 1,894 + 920 + 1,520 = **6,678** |

The per-stage V tuples `(register operations, VF groups, joins)` are (64,1,1), (1984,10,3), (1648,6,5), (736,4,4), (1152,8,8). These are engineering budgets, not compiler counts. For instance the normalization allowance includes 128 gather/scale/square/accumulate steps, eight row reductions, scale handling and 32 refined vector divisions. Selection budgets four groups of 16 projected columns at eight operations each, four special columns at eight each and 24 group operations. Restore and lookup reserve 20 and 10 operations per axis plus 48 per group. See the formulas in `work` in the script. Reprice the V and UB paths together if the actual access patterns serialize.

### Sensitivity and decision thresholds

| Scenario, analytical cycles | N=1 | N=2 | N=4 | N=5 | N=8 | (8−4)/4 |
|---|---:|---:|---:|---:|---:|---:|
| Dual GEMM base | 11,896 | 17,621 | 30,977 | 37,655 | 57,689 | **6,678** |
| Output credit before normalization | 11,896 | 17,621 | 31,493 | 38,429 | 59,237 | 6,936 |
| 2× register work cost | 17,480 | 28,789 | 53,313 | 65,575 | 102,361 | 12,262 |
| Reverse transfer 854 cycles | 12,536 | 17,621 | 30,977 | 37,655 | 57,689 | 6,678 |
| BOOT 4,800 cycles later | 13,075 | 18,800 | 32,156 | 38,834 | 58,868 | 6,678 |
| AIV1 preparation +256 cycles | 12,152 | 18,133 | 32,001 | 38,935 | 59,737 | 6,934 |
| SIMD20 control, dense budget | 12,115 | 20,169 | 36,277 | 44,331 | 68,493 | 8,054 |

1. **Cold start.** At base cost the initial gate completes at 34 and first R becomes FIX-eligible at 3,655. There are 3,621 cycles of slack to that operation in this abstraction. An additional 4,800 exposes 1,179. The one-strip path also has 953 cycles waiting for P0 after Q preparation, with no second R to cover the dependency. Keep the dedicated cold comparison.
2. **Steady state.** P0 finishes FIX at 9,054 during R1 work. Both lanes begin selection at 12,369, send FREE by 13,319 including h, and finish the codec at 14,809. R2 finishes FIX at 13,527. In the symmetric N8 model, all subsequent READY signals arrive before consumer demand, even while the producer accumulates 35,811 cycles of landing-credit gaps. With lane skew the faster AIV sees 924 cycles of late READY over N8. This falsifies any unconditional zero-wait claim. Holding output FREE too early adds 258 cycles per interior strip because the previous two stores outlast the snapshot.
3. **Control.** SIMD20 retains Cube R, exact lookup and the direct landing. It drops Q/P transfers, the 128-operation Q pack and the projection weight load. Its hypothetical dense cost of 28 register operations per channel gives 8,054. With other assumptions fixed, about `(736+128)/(4×20)=10.8` per channel breaks even in V work. Exploit sparse columns and compare actual full latency. The control's cold load is simplified to the same 13,312 B AIV budget. Its implementation can reuse the 512 B auxiliary panel for the remaining weights.
4. **Independent tick budget.** The ten interior AIV samples leave `13274−4512.8−3745.2=5016` ticks for retained work including the old residual. Replacement work and newly exposed waits would need to fit roughly **8,179.25 ticks** if that retained cost held and endpoint differences were negligible. This screening figure mixes two measured endpoints and is approximate. Use matched role-envelope measurements for selection.

## 6. Verification order before any performance claim

1. **Host first.** Re-run the scripts below. Generate new oracle inputs in memory with printed seeds. Include identity and permuted axes, both parities, signed zero, impulses, ties around the winning margin, cancellation, nondegenerate rows and zero/zero handling. Check all 56,881 labels, changed sigma words, codebook bounds and restoration against the frozen oracle. Require the exact LUT inverse and active-coverage counts. Test N=0,1,2,3,4,5,8, row/lane offsets, tagged ownership, protected table bytes and all tail branches. Treat historical data as reproduction evidence only.
2. **Only after design review.** Keep experiments isolated under `tests/sim/kernel/` and corresponding test-only targets. Strict BiSheng `-O2 --npu-arch=dav-3510 --asc-aicore-lang` build and independent source/ISA review must verify protocol, B-half reuse, full-M landing, exact Q layout, no GM relay, no hidden micro synchronization, template unrolling, dynamic launch bytes, zero private/argument spills and the register budget. Validate a lane-tagged split/SSBuffer round trip before believing projection scores. If a hardware path or the precision gate fails, retain the direct-rotation control and document the failure.
3. **Bounded later measurements.** Stock pinned harness, same one-triplet workload, no observer changes. Use 0x5A outside active regions, between slots and on guard bands, with a pre/post census. Compare only active outputs. Time preparation separately. Enforce launch and outer watchdogs, exception-dump census, finalized session and cleanup checks. Run 1→2→4→8 only after each preceding pass. Use identical counts on every role. Defer 32/33/48/64/128 and all multi-wave ladders. No reset hacks.
4. **Compare one change at a time.** Retain Wave 6, direct R plus original search, direct R plus 20-channel search, that control plus lookup, then the dual-GEMM proposal plus lookup. Keep table and output semantics fixed. Compare T1, T4, T8, marginal, min cosine, worst relative error, sigma drift, fallback count (must stay zero), GM payload and same-ELF FULLLOG event times. Record real reads before overwrite, Q half completion, blocked FIFO heads and paired labels. Only a passing measured marginal below 13,195.25 in the matched scope justifies a new CAModel baseline. Hardware latency and integration remain separate.

### Reproduce this research

Use Python 3.10+ and NumPy from this directory. The following PowerShell commands use the interpreter tested on this workstation. The host checks read the archived fixture and the local profile. No CAModel or device access is needed. Scripts regenerate only this directory's JSON and chart.

```powershell
$pythonExe = "$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
& $pythonExe -B projection.py
& $pythonExe -B cpm.py C:/PipeSim/profiles/ascend950pr.json
& $pythonExe -B check_schedule.py
& $pythonExe -B timeline.py
```

Source anchors are the [handoff](../../HANDOFF_STATE.md), [Wave 6 final report](../e8_pipeline_evolution_20261210/wave6/FINAL_REPORT.md), [eight-strip metrics](../e8_pipeline_evolution_20261210/wave6/slot-01/rot-aic-m64-v1/CASE8_FRAME_METRICS.json), the seven requested skills in `C:/ascend-kernel-skills` at `6770e01`, and `C:/PipeSim/ASCEND_950_ARCHITECTURE.md` with `profiles/ascend950pr.json`. Both tracks map the rules to the specific local SDK, ISA and trace evidence. Core HEAD at review was `4a60ceb`.
