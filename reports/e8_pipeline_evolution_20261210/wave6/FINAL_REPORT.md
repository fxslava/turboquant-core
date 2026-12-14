# Wave 6 — AIC rotation + symmetric dual-AIV M64-V

The inverted hybrid completes end-to-end BF16 input to 16-bit E8 labels and FP32 row sigmas on 1, 4 and 8 regular strips. Its four-to-eight-strip marginal active cost is **13,195.25 ticks/strip**, **22.64% lower** than Wave 5 M64-V's 17,058 ticks/strip (1.293× marginal throughput). Minimum reconstructed-row cosine against the frozen Python quantized reference is **1.0** in all runs. This is a bounded CAModel experimental result, without production promotion.

## Workload and completed measurements

Each strip contains 16 BF16 rows of D=256, yielding 512 E8 labels and 16 FP32 sigmas. A single MIX_AIC_1_2 triplet streams every strip; these results do not use a larger grid. The eight-strip case covers all 4,096 E8 blocks. Setup and oracle preparation are separate from device timing. The active column is the earliest role start to latest role completion envelope, collected after checked Session finalization; it is not a sum of engine busy cycles.

| Candidate | Strips | Active role-envelope ticks | Total model ticks | Minimum reference cosine |
|---|---:|---:|---:|---:|
| Wave 5 M64-V | 1 | 27,731 | 32,481 | 1.0 |
| Wave 6 inverted hybrid | 1 | **29,433** | **34,049** | **1.0** |
| Wave 5 M64-V | 4 | 81,750 | 86,504 | 1.0 |
| Wave 6 inverted hybrid | 4 | **73,222** | **78,085** | **1.0** |
| Wave 5 M64-V | 8 | 149,982 | 154,891 | 1.0 |
| Wave 6 inverted hybrid | 8 | **126,003** | **130,823** | **1.0** |

Four-strip and eight-strip batches use 10.43% and 15.99% fewer active ticks. The one-strip case costs 6.14% more active ticks, so the improvement is a streaming-batch result rather than a cold-start win. The first-to-fourth marginal is 14,596.33 ticks/strip; the four-to-eight marginal is `(126003 - 73222) / 4 = 13195.25`. Primary outer wall times were 11.62 / 35.93 / 69.86 seconds; simulator wall time is not NPU latency.

Primary receipts: [1 strip](slot-02/rot-hybrid-host-v1/CASE1_RESULT.json), [4 strips](slot-02/rot-hybrid-host-v1/CASE4_RESULT.json), [8 strips](slot-02/rot-hybrid-host-v1/CASE8_RESULT.json).

## Implemented architecture

AIC loads unscaled BF16 Pi-transpose (128 KiB) into L1 once. Each raw 16×256 strip uses native BF16/FP32-accumulating rotation. Four on-chip N=64 panels respect physical L0B capacity and reuse the same L0A query loaded once per strip. The complete 16×256 FP32 rotated strip is written with one whole-strip Fixpipe transfer into an S=4 GM ring. This is on-chip rotation paneling, not GM microtile fragmentation.

Both AIVs consume each rotated strip in parallel: AIV0 owns rows 0–7, AIV1 rows 8–15. Each executes verified Wave 5 normalization, two native fused residual refinements, canonicalization, register-resident FP32 64-prototype search and uint16 label reconstruction. Search and normalization headers are byte-identical to verified Wave 5. Existing normalization applies the rotation's 1/16 factor exactly once. No 512×64 score matrix crosses GM. There is no FP8/FP4/Ozaki packing, finite-recovery queue or fallback drain in this candidate.

GM ring storage is 65,536 bytes; each AIV uses 70,912 bytes UB with 32-byte skew retained. Resident Pi plus raw L1 slots occupy 148,480 bytes; L0A uses 16,384 bytes, double-buffered L0B 65,536 bytes and L0C 32,768 bytes. Both AIV read-retired acknowledgements are required before a ring slot can be overwritten; these acknowledgements are distinct from final label completion. Reuse and final drain waits share the MTE2 FIFO and join to scalar control, preventing a scalar drain from stealing an earlier FIFO credit.

Device ELF SHA256: `4b31e53ebc1391e4ebe42d4dc22271700e893bcc30b1bb7946160d74af4c4ee6`. [Source/build handoff](slot-01/rot-aic-m64-v1/CODER_HANDOFF.md), [hardware review](slot-01/rot-aic-m64-v1/HARDWARE_REVIEW_1.md), [table contract](slot-02/rot-hybrid-host-v1/ROTATION_TABLE_CONTRACT.json).

## Accuracy

All three runs have zero label differences, guard errors and model exceptions. Sigma is bit-exact for 1 and 4 strips. The eight-strip case has one FP32 sigma difference at zero-based row 112: actual 1.0026720762252808 versus reference 1.0026721954345703, −1 ULP (absolute error 1.1920928955078125e−7). Direct BF16 reconstruction comparison has zero differing words over 4,096 / 16,384 / 32,768 output words. See the [precision diagnostic](slot-02/rot-hybrid-host-v1/PRECISION_DIAGNOSTIC.json); binaries are preserved under `slot-02/rot-hybrid-host-v1/device-output/`.

Acceptance is cosine >=0.995 against the unchanged Wave 5 full-orbit/Lloyd-Max **quantized** reference. The book has 56,881 complete-orbit points and the accepted uint16 orbit-rank label ABI. This is not a claim of cosine 1.0 against raw unquantized BF16; the raw-quality study is preserved separately in the [Wave 5 baseline](../wave5/VERIFIED_BASELINE.md). No codebook or dequantizer change was introduced by this pivot.

## Complete-frame Gantt

Same-ELF FULLLOG replays reproduce active ticks exactly: four strips 73,222 (total 78,562), eight strips 126,003 (total 130,570). All numerical, guard, finalization and cleanup checks pass. Total ticks outside the measured role envelope vary between captures; primary totals above remain unchanged.

Strip frames span AIC raw-GM MTE2 through whole rotated-strip Fixpipe and both ready releases, and each AIV's ready/read phase through final uint16-label MTE3. Early ring read acknowledgements are not search completion. Exact DMA execution-start events are absent, so starts and overlap are reported as causal bounds from FIFO pop/retirement. Frame occupancy is distinct from SIMD/MMAD execution.

Measured [4-strip Gantt](slot-01/rot-aic-m64-v1/CASE4_GANTT.svg), [8-strip Gantt](slot-01/rot-aic-m64-v1/CASE8_GANTT.svg), [4-strip metrics](slot-01/rot-aic-m64-v1/CASE4_FRAME_METRICS.json), [8-strip metrics](slot-01/rot-aic-m64-v1/CASE8_FRAME_METRICS.json) and the detailed trace report in the same directory retain strip identities, readiness, DMA, MMAD, SIMD and label endpoints. Four strips prefill rotation before steady search. Eight strips advance beyond adjacent strip indices, so adjacent-index and any-concurrent-strip intersections are both retained. AIC still has ring-reuse waits; the throughput win does not imply 100% duty cycle or zero exposed waits.

The eight-strip unique interior AIC frame envelope is 25,623–29,597 ticks. Its overlap with both AIV search frames across any concurrent strip indices is 22,357–24,140 ticks, a conservative ratio bound of 75.54–94.21%. Restricting to adjacent Search(t−1) gives 222–2,770 ticks (0.75–10.81%) because the ring allows rotation to run several strips ahead. These are frame-time bounds, not engine utilization. Two BF16 MMADs for rotation strip 5 retire on the same ticks as vector instructions on both AIVs (13,756 and 13,885). Strictly interior paired-label completion intervals span 13,085–13,419 ticks. Fix6/Fix7 still expose read-credit dependency gaps of 17,982 / 13,498 ticks. See the [complete measured frame report](slot-01/rot-aic-m64-v1/MEASURED_FRAME_REPORT.md).

## Admission and reproducibility

Strict BiSheng build for dav-3510 / MIX_AIC_1_2 passes with 90 VF records, all zero private and argument stack bytes (maximum 20 vector registers). Independent review passes synchronization/visibility and slot-generation reuse, UB/resource limits, buffer bounds and nonfinite/tail address safety. No hot-loop DataSyncBarrier<ALL>() or AIC GetSubBlockIdx deadlock is present. The read-only Wave 4 supervisor and teardown retain the 180-second outer watchdog; all five primary/trace captures finalize and verify owned-container cleanup.

Runs use stock CANN 9.2.1 and image `quay.io/ascend/vllm-ascend:v0.30.0-a5`, image ID `4f78ac408902e0f63baf2294da86bfde62211788492cffb8f54026d9238214bc`. Compile target Ascend950PR_9599; pinned simulator uses commonmodel/HAL9589 runtime. No preload, observer bypass or log-formatter modifications. Source/build artifacts remain isolated from production code.

## Preserved diagnostic lanes

Completed prior full-strip **Cube-search FP8** remains a negative diagnostic baseline: active 60,455 / 141,800 / 256,951 ticks, minimum reference cosine 1.0 / 0.996519 / 0.996486, and marginal 28,787.75 ticks/strip. See [Cube-search trace report](slot-01/strip-ring-v2/COMPLETE_FRAME_REPORT.md) and [FP8 report](FP8_FINAL_REPORT.md). The Vector FP8 storage/decode experiment remains in [Vector results](slot-02/VECTOR_RESULTS.md), with a matched grid baseline and no throughput win.

Four-slice FP4 host validation reaches 0.994882 at the user-approved 0.9945 FP4-specific threshold. Source and half-score/aliasing studies are preserved, but FP4 was **not compiled or benchmarked** before this pivot. There is no measured FP4 Gantt. The inverted candidate above retains the standard 0.995 threshold.

Production and integration are not promoted. V1–V4 serving/integration validation remains unrun. Source revisions remain core `4a60ceb7b5a6caa927619e5a6568e0f6336c64af` and integration `fc0b89313ff456937138b9d4b7563974167d2f9c`.
