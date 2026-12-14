# Sorted release assessment and eight-row scatter

**Superseded release decision.** The [subsequent golden sign-off](../golden_gate/RESULTS.md) lifted the frozen Sorted candidate hold. The original measurements and historical decision follow.

**KEEP Sorted as the reference. HOLD release. ITERATE scatter for packet placement.** Sorted passed V1–V3 in the isolated diagnostic entry. V4 verified the recorded event sequence, but actual engine intersections remain unverified. The source analyzer still reports 50 fatal findings per build. Neither candidate meets the requested literal zero-fatal condition. No serving changes or hardware claim.

[All timings and trace counts](TABLES.md) · [Machine-readable checks](GATES.json) · [Independent review](review/README.md) · [Sorted baseline](../polish/RESULTS.md) · [Workflow](../../../docs/E8_KERNEL_WORKFLOW.md) · [Gate definitions](../../../docs/REFINEMENT_OF_E8_KERNELS.md)

## Measurement

Serial MIX 1C2V, one block, 16 rows per strip, dav-3510 Ascend 950PR CAModel, CANN 9.2.1. The image quay.io/ascend/vllm-ascend:v0.30.0-a5 was pinned to sha256:4f78ac408902e0f63baf2294da86bfde62211788492cffb8f54026d9238214bc. [Sorted](../polish/slot-06/BUILD_RECEIPT.json) and [scatter](slot-07/BUILD_RECEIPT.json) ran from isolated tests/sim/kernel builds. Slot 06 reused the frozen Sorted ELF. Slot 07 changed only AIV addressing and its schedule arguments. Slot 08 built the [common packet runner](slot-08/HOST_BUILD_RECEIPT.json). The medium Coders and high Reviewer completed one review round before admission. [Registry claim](claim.json), per-slot [06](admit-slot-06.json) and [07](admit-slot-07.json) admission, separate native paths and named jobs provided isolation without a host-wide lock.

Primary regular prefixes, LOGOFF, one run per cell. Active spans earliest role start through final role completion. Total includes model overhead. Wall subtracts runner oracle preparation from supervised elapsed time. Device is the timed runtime interval. Sorted here is the requested archived flat-output comparator. Its N=8 case cannot write two interleaved packets with a single pair of rebased pointers. See the same-runner controls below.

| N | Sorted active / total | Scatter active / total | Δ active | Sorted wall / device s | Scatter wall / device s |
|---:|---:|---:|---:|---:|---:|
| 1 | 16,232 / 20,436 | 16,607 / 21,409 | +375 | 7.287 / 5.627 | 7.457 / 5.801 |
| 2 | 22,707 / 27,584 | 23,169 / 28,292 | +462 | 12.440 / 10.823 | 12.182 / 10.481 |
| 4 | 34,869 / 39,873 | 35,404 / 40,826 | +535 | 21.103 / 19.452 | 21.453 / 19.675 |
| 8 | 59,341 / 64,198 | 59,232 / 64,326 | −109 | 38.198 / 36.329 | 39.015 / 37.225 |

**Marginal active ticks per strip** equal (active₈ − active₄) / 4. Scatter measures **5,957** versus **6,118**, down **2.63%**. The N=4 penalty contributes 535 of the 644 ticks of difference across the four added strips. At N=8 the active advantage is 0.18%, total increases 128 ticks, and wall increases 0.816 s. FULLLOG reproduces all eight primary active counts. Host contention can affect wall times. No statistically established throughput win.

The [fixture preparation](FIXTURES.json) took 0.6752 s outside the launches. CPU reference computation for scatter N=1/2/4/8 took 1.413 / 2.424 / 5.343 / 14.046 ms. Runner preparation took 2.246 / 2.241 / 2.788 / 1.498 ms separately. [Archived host setup](../pool/HOST.json) took 0.8137 s including 0.0320 s reference work. [Full tables](TABLES.md) include the control, dyadic, odd-tail, FULLLOG and additional STAT probe timings.

### Placement control

The [control](controls.py) reused the scatter ELF, runner, input and oracle with sequential eight-row runs starting at row 64. At N≤4 the expected full cache is byte-identical to the matching Sorted packet fixture. N=8 crosses a packet boundary. With identical scatter code, permutation adds 168 active ticks at N=8. The control slope is 5,930.5. The evidence supports a grouped scatter capability, with no basis to attribute the lower marginal measure to noncontiguous writes.

| N | Sorted packet active / total | Scatter sequential active / total | Permuted minus sequential active |
|---:|---:|---:|---:|
| 1 | 16,241 / 20,468 | 16,611 / 21,410 | −4 |
| 2 | 22,668 / 27,560 | 23,225 / 27,920 | −56 |
| 4 | 34,812 / 39,815 | 35,342 / 41,123 | +62 |
| 8 | outside single packet | 59,064 / 64,726 | +168 |

## Release gates

* **V1 PASS, isolated scope.** The [capacity-one replay](tokens.py) expands N=0…8 for one AIC and two AIVs, single landing and depth-two raw, L0 and private slots. Per-engine FIFO dependencies, scalar issue, tagged quorum legs, ownership paths and terminal joins pass. All [seven injected defects](tokens.json) fail at N=4, including a balanced premature re-prime. This manual model excludes finite issue queues and memory visibility. The [repository host test](slot-08/contract.log) also passed. Its generic arena and recurrence are separate from this candidate.
* **V1 canary PASS.** Seven fresh one-strip FULLLOG launches cover first, middle, last, last strip of a packet, first of the next, equal-magnitude ties and zero. [Exact inputs](prepare.py) use distinct plane/head seeds, signed axis markers and powers of two. Group maxima 1…32 increase strictly, with additional 12, 8, 4 components yielding norm 108. Inverse rotation is BF16-exact and checked by forward rotation. Row maxima increase. Each launch selects one region in a full 2-plane × 4-head × 4-packet × 4,352-byte cache. The test exercises independent regions across launches. Multihead live ingress remains out of scope.
* **V2 PASS.** N=2, 32 rows in one block. Both slot IDs were primed, consumed and drained. Dyadic paired label retirements were 18,023 and 24,609. Regular and exact packet guards pass.
* **V3 PASS.** N=4, 64 rows in one block. Both slot generations wrap. Dyadic paired label retirements were 17,960 / 24,756 / 31,078 / 36,687. The interior delta was 6,322. Regular archived N=4 gave 6,225. Archived N=3/5 and fresh scatter N=3 cover odd drains. The N=8 extended comparator uses the original one-block diagnostic entry.
* **V4 PARTIAL.** [Trace census](census.py) checked 17 individual FULLLOGs with per-role, engine, opcode, event ID and generation detail. All observed local routes balance with SET ≤ WAIT ≤ next SET. END follows terminal waits. Each generation shows four MMADs before the full-M FIX completion, READY after FIX, both READY waits before snapshots, and the snapshot V→S and UB join before each RETURN dispatch. AIC FREE waits retire after both contributions and before the next FIX completion or terminal drain. Both BOOT sends precede the single late BOOT wait completion. AIV cross-core SET is visible at pop only. Its exact retirement tick is unavailable. At N=8, 124 AIC and 165 local pairs per AIV agree with the model, plus 34 Mode 2 legs. The [ledger](TABLES.md) separates issue, pop and retirement. AIV pop vs retirement totals differ by 192 per lane in both N=8 logs. RV_SEND, RV_SMEM_BAR, cross-core SET, DSB and scalar records have asymmetric coverage. No missing timestamp was filled in.
* **Strict analyzer HOLD.** [Sorted raw scan](../polish/sorted-analyzer.json.gz) and [scatter raw scan](review/scatter-analyzer.json.gz) each contain 50 fatal, 56 warning and two informational findings. Independent reconciliation covers 43 AKA1004 register/arena checks, six AKA2012 SIMD launches classified as SIMT, and one AKA2001 branch-pairing finding. No AKA2003. The [audit](review/audit.json) finds identical AIC object and all eight SIMD bodies, 90 static VF calls, zero VF stack arguments and frame bytes, peak 21 vector and eight predicate registers. The original opcode regex missed long VF words. The independent census includes them. Scalar stack accesses remain. No VF spill or ISA ordering defect was identified. A clean unsuppressed scan is still required for the requested sign-off.

### Numerical and guard evidence

[Validation](validate.py) rechecked all 27 new receipts and 10 archived Sorted receipts against independent CPU E8 outputs. Minimum row cosine **0.9999999999999998** against the frozen quantized reconstruction, maximum relative L2 **0**, zero label and BF16 word differences, maximum **0 BF16 ULP** everywhere. Zero/zero counts as cosine one. Every regular N=8 case has exactly one FP32 sigma difference at zero-based row 112, **0x3f805790 → 0x3f80578f** (−1 ULP). Labels and sigma match the frozen device streams exactly. The full-cache check admits only that separately verified scale word. All other bytes match. Exact dyadic scales match bit for bit.

All 27 packet runs verified input snapshots, inactive cache 0x5A, exterior guards and adjacent 0x7FC0BEEF sentinels. Exceptions and guard failures were zero. Regular N=8 checks 130,560 inactive bytes. This establishes coverage for the specified fixtures and aligned eight-row runs. It does not establish safety for arbitrary per-row scatter.

## AIV cadence and V4 limits

Mean ticks across ten N=8 AIV intervals, both lanes, ending at zero-based strips 2…6. Each runs from the preceding last lookup retirement to the current last lookup retirement. VF times use the model's real execution field. Residual includes dispatch, waits and gaps. [Sorted trace](../polish/sorted-n8-analysis.json) · [Scatter trace](scatter-n8-analysis.json) · [Attribution](attribute.py)

| Stage | Sorted | Scatter | Δ |
|---|---:|---:|---:|
| Landing snapshot | 351.3 | 359.4 | +8.1 |
| Normalization, sigma and SoA | 1,729.1 | 1,741.5 | +12.4 |
| Canonical sort | 590.0 | 590.0 | 0 |
| SIMD20 MIPS | 1,557.2 | 1,557.2 | 0 |
| Restore sign and coordinates | 627.6 | 627.6 | 0 |
| Rank and labels | 759.4 | 759.4 | 0 |
| Residual | 413.0 | 426.4 | +13.4 |
| **Interior interval** | **6,027.6** | **6,061.5** | **+33.9** |

Each lane retired 61,472 RV records, 144 VFs and 512 RV_VSCATTER instructions in both traces. Paired label deltas were 6,453 / 5,606 / 6,374 / 5,497 / 6,376 for Sorted and 6,401 / 5,559 / 6,399 / 5,646 / 6,343 for scatter. Rotation FIX retired 4,318–4,935 and 4,998–5,656 ticks respectively ahead of the first AIV READY wait retirement in those strips. The final AIV completed 6,051 and 5,979 ticks after AIC. The slower lane changes from AIV1 to AIV0. The evidence points to AIV cadence and drain variability. Normalization and MIPS remain the largest measured stages.

The CCU EXECUTE stream lacks LOAD_2Dv2, MMAD and FIX_L0C_TO_DST execution starts. An additional [STAT probe](slot-06/config.json) produced empty AIC and AIV profiles. For the half-open window from FIX[1] to FIX[6], the union of each engine's pop-to-retire spans gives the following **in-flight intersections only**. All actual execution intersections remain unverified. No V/MTE3 overlap claim.

| Trace | Window | MTE1 ∩ Cube | MTE1 ∩ FIX | Cube ∩ FIX | All three |
|---|---|---:|---:|---:|---:|
| Sorted | [9,607, 43,417) | 1,498 | 0 | 0 | 0 |
| Scatter | [9,634, 43,414) | 1,498 | 0 | 0 | 0 |

## Layout, placement and ordering

* [Cube](slot-07/source/e8_rot_cube.h) retains WHT exclusively, late Mode 2 BOOT 8 after issuing rotation work, split-M FIX to offset zero, READY 9 and both-lane RETURN 10. The payload is 8,192 B raw + 1,024 B labels + 64 B sigma = **9,280 B/strip**. [Scatter](slot-07/source/tests/sim/kernel/e8_pipeline.cpp) adds two immutable u32 descriptor reads, **9,288 logical B/strip**. Physical cache-line traffic is unmeasured.
* The runner validates unique aligned bases 0…248. Permutation uses 8 × ((19 + 13j) mod 32) for run j. Each AIV writes one contiguous 512 B label DMA and one 32 B sigma DMA per strip. The 4,352 B packet aligns both. No per-row fragmented 4 B stores. [Review](review/README.md) enumerated 256 legal positions. Trace validation reconstructs one common cache base from the actual source/destination addresses and sizes for every fresh FULLLOG.
* [Private UB](slot-07/source/e8_wave5_vector_layout.h) is **58,368 B/AIV** against 221,184. Each 8,192 B snapshot has stride 8,224. Each 544 B output pair has stride 576. Both include 32 B skew, with residues 32 and 64 mod 256. All starts align to 32 B. The last prototype ends at 57,344 leaving 1,024 B including the 256 B read pad. The normalization gather covers exactly 2,048 FP32 elements. Eight masked eight-word norm stores feed one 64-word load. Sigma stores eight words.
* Under the 32 B, eight-group model, 288 B prototype and 1,056 B SoA pitches advance one group. Every normalization 64-lane scatter spans eight groups and the full transpose writes 2,048 unique addresses. Restore uses 64 × axis + lane, unique across all 40,320 axis permutations. Its 256 B plane spacing repeats bank groups, so bank contention remains possible. No conflict counter is available.
* The scalar dispatcher handles strip scheduling, addresses and status only. Slot templates unroll the pair with singleton and parity drains. Copy and compute micro-routines have no event/barrier calls. SIMD wrapper-local store/load fences remain. Every VF has V→S completion and UB DSB #2. No SIMT VF, hot global barrier or Mode 4 reset. V→MTE3 gates both DMAs and MTE3→V protects reuse before normalization. Three 128 B dcci status lines are disjoint.

## Replay and provenance

The [runner](run.py) pins SHA-256, registry admission, supervisor and case fixtures. Native build and run roots are /home/dmin/work/e8_polish_20261214 and /home/dmin/work/e8_release_20261214 in Ubuntu-22.04. Commands and native dump paths are retained with each receipt. After a fresh isolated lease and ELF admission, use the commands below from this directory. The supplied registry receipt is historical. Keep reruns in fresh output paths to preserve the one-trace-per-case analysis.

```bash
OPENBLAS_NUM_THREADS=1 python3 -B prepare.py
python3 -B controls.py
python3 -B tokens.py
bash host_contract.sh
python3 -B run.py first+ middle+ last+ edge+ next+ tie+ zero+ depth+ wrap+ regular1 regular2 regular4
python3 -B run.py scatter1 scatter2 scatter4 scatter8 scatter8+ scatter1+ scatter2+ scatter4+ markers odd
python3 -B run.py contiguous1 contiguous2 contiguous4 contiguous8
# Root read access to native simulator dumps is required for these two steps.
python3 -B census.py
for n in 1 2 4 8; do python3 -B attribute.py scatter "$n"; done
python3 -B validate.py
```

[Build incident](slot-08/BUILD_NOTES.md) records the inadvertent historical host rebuild, unchanged executable SHA-256 and restored receipt timing. The [rebuild receipt](slot-06/rebuilt_legacy_host.json) is separate. [Cleanup census](CENSUS.json) · [Registry release](release.json). Before promotion, obtain engine execution starts and a clean source scan. Keep production ingress gated.
