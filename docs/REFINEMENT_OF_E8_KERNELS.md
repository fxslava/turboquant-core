# Refinement of E8 kernels

This baseline covers the native E8 2-bit reshape-and-cache prefill on
`MIX_AIC_1_2` (one AIC and two AIVs). The build target is `dav-3510`,
`Ascend950PR_9599`, with CANN 9.2.1. Use the
[E8 kernel workflow](E8_KERNEL_WORKFLOW.md) for build targets, case geometry
and evidence collection. The remediation below is pending implementation
approval.

## 1. Operator and cache contract

Start from the 16-token, four-KV-head, D=256 rotation schedule in
[`routine_reshape_batch_pipeline.hpp`](../src/turboquant/ingress/native/routine_reshape_batch_pipeline.hpp).
The shared routine currently writes 4-bit LM4 data. E8 device ingress is
gated. Reuse the rotation and scheduling structure for a format-specific E8
path. Use those same processing functions from the canary and the native E8
entry point.

Map the harness's KV4 / `LloydMaxKv4` examples to E8 lattice encoding. Each
8D group yields one `uint16_t` codebook index. At D=256 there are 32 groups,
so one token has **64 B of labels plus one 4 B FP32 scale** per KV head and
per K or V plane. The sealed 64-token packet places 4,096 label bytes first
and 256 scale bytes at offset 4,096, for 4,352 B per plane. A token's labels
and scale occupy different spans within that packet. Use its constants and
the existing slot-to-packet mapping as the cache ABI.
[`e8_packet_layout.hpp`](../src/turboquant/common/e8_packet_layout.hpp)
· [E8 serving packet path](E8_SPLITK.md#standalone-serving-packet-path)

## 2. Capacity-one Marked Graph and memory layout

Draw the graph for the actual AIC and both AIV scalar streams and engine
FIFOs. Track each L1 ingress slot, L0A/L0B operand region, L0C accumulator,
AIV landing panel and packed label/scale slot by generation. Use a
capacity-one HardEvent place per core, route and ID. A SET goes to its
producer pipe and a WAIT to its consumer pipe. Use IDs `0..5` and pair every
route and ID exactly. Prime loop-carried free credits, reject double SETs or
zero-token cycles, and consume every remaining credit at the scope exit,
including slots unused by a short run.
[Ascend C pipeline synchronization](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_10_00065.html)

Model the outer `strip` loop explicitly. Where it drains and re-primes a
ring, await the old credits and use `SetFlag<X_S>` / `WaitFlag<X_S>` to
drain each participating queue into the scalar stream before re-priming.
SET and WAIT counts alone miss a fast new SET racing the old WAIT. Cover
MTE1 transitively through `MTE1_M` and `M_S` if an MTE1 drain is required.
For rings primed once per block and kept live across strips, carry ownership
and tokens through the loop and drain at the epilogue.

Keep the existing mode-2 protocol for the AIC-to-AIV landing ring. Model its
counted READY broadcast and FREE quorum separately from local HardEvents,
with correct contributions from both AIVs and bounded outstanding credits.
A READY generation depends on completed Fixpipe writes. A FREE contribution
depends on the issuing AIV's last landing read. Packed label and scale
storage becomes free after the corresponding MTE3 stores retire.

At V0, assert 32 B tensor and DMA alignment, the explicit 32 B skew and the
intended distinct bank placement of paired UB slots. Assert all live ranges
are disjoint, fit the per-core SRAM budgets, and leave an addressable
256 B read pad beyond the UB payload (`kArenaEnd + 256 <= kUbWindow`).
Check masked or padded vector reads from short scale and reduction buffers
against neighboring lifetimes. Compile V0 project code with
`-Wall -Wextra -Werror` and record host and device compile coverage using the
[repository warning policy](BUILD.md#architecture-and-warning-policy).

## 3. Shared block guard

Reuse [`turboquant_wave_protocol.hpp`](../src/turboquant/common/turboquant_wave_protocol.hpp),
which also builds as a CCE-free host header. Compute the logical block the
same way for AIC, AIV0 and AIV1. For a whole-share launch,
`total_strips = TotalStrips(numTokens, tokensPerCore)` is the number of
worker shares, and `StripsPerBlock(tokensPerCore)` is the physical count of
16-token strips processed by each worker. In the shared kernel entry, return
on `block >= total_strips` **before `InitSocState()`**, tensor construction,
event priming, or GM address arithmetic. Zero share width must return a
count of zero. Validate whole shares, slot mapping and packet bounds on the
host before dispatch. Test zero width, empty input, an in-range last block
and the first block beyond the last share. Launch an extra guarded block in
the one-strip canary and check that all three roles stay inactive.

## 4. E8 prefill refactor checklist

1. **Double-buffer L0A, L0B and L0C.** In `GemmChunk<PHASE>` use
   `parity = PHASE & 1u` for the L0 regions and replace `kEvtL0 = 0` with
   `l0_evt = parity` on the L0 producer and consumer routes. Keep a single
   resident rotation-table region in each of L0A and L0B and double only
   their writable operand regions. At current geometry each L0A/B needs
   32 KiB of tables plus two 8 KiB operand regions (48 KiB per memory).
   L0C needs two 16 KiB FP32 accumulator regions (32 KiB total).
   Preserve the 512 B L0A/B and 1,024 B L0C alignment and verify generated
   placement. Keep independent credits for operands and accumulators so
   MTE1 can load phase p+1 while Cube computes p and Fixpipe reads p−1,
   even though p+1 and p−1 have the same parity.

   Split the MTE1 loads from `GemmChunk` so `RunCubeSteadyPhase` can enqueue
   the next existing phase's loads before a scalar READY-publication fence
   blocks issue. Those loads wait for L1 ready and the operand parity to
   become free. They do not need a landing FREE credit, which guards the
   later Fixpipe write. Issue the lookahead once and suppress it at the
   final phase of the final strip.

   | Route | Meaning for parity `l0_evt` |
   | --- | --- |
   | `M_MTE1` | L0A/B operand region free after the last Mmad read |
   | `MTE1_M` | L0A/B operand region ready after its loads |
   | `FIX_M` | L0C region free after the last Fixpipe read |
   | `M_FIX` | L0C region ready after accumulation |

   Prime and consume both parity credits in `ExecuteCube`. Keep L1 routes
   indexed by their L1 slots. Audit `kEvtEpilogue` on `MTE2_MTE1` and
   `MTE1_M` for slot-0 aliasing with table ingress, and verify the table
   waits retire before the route/ID is reused. Preserve phase order within
   each engine, AIV owner selection and packed-slot mapping while proving
   the schedule.
2. **Remove redundant scalar rendezvous.** Remove the `FIX_S` pair on
   `kEvtRendezvous` after the landing-free wait in `GemmChunk` and the
   `V_S` pair on `kEvtRendezvous` after the landing-ready wait in
   `RotateAndQuantise`. Check the lowered code and traces for the
   ordering already provided by the FREE/READY waits and engine FIFO order.
   Keep or replace with a verified dependency the producer completion
   fence before each scalar-issued READY/FREE announcement, including
   the `FIX_S` that protects the READY broadcast after both writes.
3. **Remove the identity UB copy.** Eliminate
   `Muls(cast, landing, 1.0f)`. Read the Fixpipe landing through the first
   real vector operation, using the existing K and V layout strides, and
   write an independent work buffer only where the transform needs one.
   Move the AIV FREE contribution behind the last actual landing read.
   Recompute landing live ranges and repeat the token model before relying
   on the shorter path. Gate the packed-slot store with `V_MTE3` and
   recycle it with `MTE3_V` after both labels and scales are stored.
4. **Vectorize E8 encoding on `PIPE_V`.** Replace the nibble packing and
   Lloyd-Max epilogue in the E8 branch of `RotateAndQuantise` with
   vector layout conversion, per-token scale reduction and normalization,
   and lane-parallel 8D E8 codebook search and index selection. Batch
   token/group lanes, vectorize distance comparison and tie selection, and
   tile candidate lookup to fit UB. Match the reference's rotation basis,
   scale formula, group order, label convention, ties and zero handling.
   Store the resulting `uint16_t` rows and FP32 scales into their packet
   spans. Confirm the instructions run on Vector and the arithmetic
   has no per-element scalar tensor access. On varied inputs require
   decoded BF16 values within one BF16 quantum (at most 1 BF16 ULP) of the
   E8 oracle. On exact dyadic fixtures require byte-identical indices and
   scale bits and 0 BF16 ULP after reconstruction.
5. **Verify each change before stacking the next.** Establish the boundary
   fixture and small-run comparator first. Hold arithmetic and geometry
   fixed when timing schedule changes. Record the vector encoder's
   instruction count and interval separately so its cost is visible.
   Repeat V0–V4 for schedule and quantizer changes, collecting each
   candidate's own traces. Keep the production E8 ingress row gated until
   the kernel completes the applicable numerical, trace and final
   scale-out gates.

## 5. Verification ladder

| Gate | Required result |
| --- | --- |
| V0 | Strict compile, layout and ID `static_assert`s, and the CCE-free launch-guard host tests. |
| V1 | Python queue-token model and a bit-exact dyadic boundary fixture with strictly increasing per-tile maxima. Check one real 16-token strip in CAModel at the first, middle and last logical positions and at a final packet boundary. |
| V2 | `N = depth` strips within one logical block. Reach full occupancy and drain cleanly with the V1 oracle and guards. |
| V3 | `N = 2 * depth` strips within one logical block. Verify wrapped generations and measure the steady-state interval from repeated phase or strip completions. |
| V4 | Per-role issued and retired instruction census, route/ID and generation audit, and actual engine interval intersections. Show MTE1/Cube/Fixpipe overlap in the trace and report pairwise and any three-way intersection. |
| V5 | Evidence report with commands, geometry, compiler and simulator versions, canary and numerical results, trace counts, intervals, limits and explicit retractions. Record every pending, failed or unavailable gate. |

`N` counts strips inside one block for V1–V4. At depths two and four the
development set is **1, 2, 4 and 8 strips**, with each case proving the
intended reuse edge in the trace. Run only these small bounds while
developing the schedule and vector encoder. Use [the workflow](E8_KERNEL_WORKFLOW.md)
to construct the fixture and record completion evidence.

## 6. MIX block boundaries and scale-out

### 6.3 Retraction

The earlier hypothesis that the hardware scheduler leaves mode-4
intra-block flags uncleared or engine queues undrained between execution
waves was erroneous and is permanently removed. Within-block dependency
fences and outer-loop drains follow the ownership rules in §2.

### 6.5 Final post-optimization scale-out gate

After the speed changes pass the bounded ladder and the trace shows the
intended overlap and improved steady-state interval, run
`strips = 32, 33, 48, 64, 128` on the 32-block CAModel topology. Use one
strip per grid block, one dispatch per size and fragmented physical pages.
Retain the V1 case as the one-strip control. The 33- and 48-strip cases
exercise partial second waves. The 32-, 64- and 128-strip cases exercise
one, two and four full waves. Check both AIV roles and the AIC for every
logical block, including the first block of the second wave (one-based
strip 33). Verify every active packet row, all inactive bytes and input
snapshots, and audit the per-role trace. Append the results to V5 before
requesting promotion.
