# Sorted release decision and golden test inventory

**UNHELD on 14 December 2026 for the frozen slot 06 encoder candidate.** The active slope remains **6,118 ticks/strip**. The requested golden gate passed and the reviewed diagnostics have zero unresolved fatal findings on the frozen hashes. This decision supersedes the [earlier hold](../release/RESULTS.md). It covers the dav-3510 CAModel candidate. Production ingress, silicon qualification and exact engine overlap are outside this approval.

[Signed-off scope and hashes](UNHOLD.json) · [Test receipts and timings](REPLAYS.md) · [Analyzer reconciliation](ANALYZER.md) · [Fixture hashes](FIXTURES.json) · [Native scatter design](../native_scatter/PLAN.md)

The earlier hold combined the literal raw-fatal requirement with unavailable engine execution starts. The user accepted an evidence-based disposition for confirmed false positives. Rerunning the diagnostics and comparing the exact items with emitted code and observed schedule supports that change. V1–V3 and the observed V4 event ordering remain valid. No missing execution start was inferred. The V4 engine-intersection portion remains unverified, limiting performance claims.

## Controls and coverage

| Suite | Inputs, reference and harness | Fresh result |
|---|---|---|
| CPU semantic goldens | [CPU check](../../../tests/cpu/check_semantic_goldens.py), [generator](../../../golden/generate_dumps.py), [PyTorch emulator](../../../golden/turboquant_golden.py) | [PASS](cpu.log). All 11 prefill and 16 scatter binaries regenerated identically. The separate CPU E8 model checked 65,536 label patterns and 8,388,608 coordinate/scale pairs. |
| LM4 prefill strip | [Prefill manifest](../../../golden/dumps/prefill/manifest.txt), expected_key_strip, expected_value_strip and expected_scale_strip. [Runner](../../../tests/npu/test_golden_dump.cpp) | [PASS](slot-01/lm4-prefill_strip-20261214T085906Z/console.log). 21,727 total ticks, 88.319 s wall. Both planes exact, 1,179,648 bytes each. |
| LM4 prefill NZ | Same inputs, expected_key_nz, expected_value_nz and expected_scale_nz | [PASS](slot-01/lm4-prefill_nz-20261214T090101Z/console.log). 33,984 total ticks, 138.994 s wall. Both planes exact, 1,179,648 bytes each. |
| LM4 scatter | [Scatter manifest](../../../golden/dumps/scatter/manifest.txt), init caches, A/B inputs and slots, expected K/V and scales after each step. [Runner](../../../tests/npu/test_golden_dump.cpp) | [PASS](slot-01/lm4-scatter-20261214T090323Z/console.log). 28,067 total ticks, 29.073 s wall. Both steps reproduced 524,288 bytes per plane and 32,768 scale bytes exactly. |
| Prepared E8 serving scatter | [Host contract](../../../tests/cpu/test_e8_serving_contract.cpp), [short smoke](../../../scripts/check_e8_serving_short.sh), [independent packet construction and attention check](../../../tests/npu/test_e8_serving.cpp) | [PASS](slot-02/serving-20261214T090102Z/console.log). 60,562 total ticks, 282.625 s wall. Zero packet and scale mismatches, guards and drain passed. Downstream attention cosine 0.999998594, relative L2 0.0016812242, maximum BF16 ULP 0. |
| Sorted and grouped scatter | [Frozen CPU tensors](../pool/HOST.json), [packet fixtures](../release/FIXTURES.json), [archived Sorted outputs](../polish/MEASUREMENTS.json), [replay checks](replay.py) | [8/8 PASS](REPLAYS.md). Both original binaries reproduced their archived active ticks exactly. |

**LM4 conventions.** Both prefill layouts use 128 tokens in eight single-strip shares, four heads, D=256, 18 blocks of 128 rows and nonidentity page placement. In each layout 18,424/18,432 scales match bitwise. For the eight all-zero rows, the kernel stores 2⁻⁶ and the PyTorch oracle stores 1.0. All their codes and reconstructed values are zero. The stock comparator verifies this exact pair and rejects any other discrepancy. Scatter writes six even then four odd token positions sharing packed bytes in page 3. It checks full cache images after each launch. The stock [guarded buffer](../../../tests/common/camodel_session.hpp) uses 64 B exterior 0xDEADBEEF guards. The [historical record](../../../DECODE_GOLDEN_INCOMPATIBILITY.md) documents the same accepted prefill difference.

**E8 coverage.** The serving smoke tests prepared labels and scales with B=1, context 2, four KV heads, split 2 and a skipped token. It compares all packet bytes including 0xFF untouched regions before accepting the result. The encoder replays exercise the real Sorted and grouped encoders on regular BF16 input. LM4's packed four-bit cache is a separate format. Feeding its expected outputs to an E8 label comparator would be invalid.

## Frozen E8 acceptance

| N | Sorted active / total | Grouped scatter active / total |
|---:|---:|---:|
| 1 | 16,232 / 21,081 | 16,607 / 21,291 |
| 2 | 22,707 / 28,367 | 23,169 / 27,926 |
| 4 | 34,869 / 40,733 | 35,404 / 41,334 |
| 8 | 59,341 / 64,374 | 59,232 / 64,250 |

Each run processes N strips in one logical block. Marginal = (active₈ − active₄)/4, giving **6,118.00** and **5,957.00**. Model total and wall time vary. The [ledger](REPLAYS.md) separates oracle preparation, device time and supervisor wall. The archived sequential scatter control was 5,930.5. Grouped scatter remains an experiment.

* Minimum reconstructed-row cosine against the quantized reference **0.9999999999999998**, maximum relative L2 zero. Zero label and reconstructed BF16 word differences, hence zero BF16 ULP. The gate uses cosine ≥0.995 and relative L2 ≤1/128 with exact words on this frozen suite.
* At N=8 the only sigma difference from the frozen CPU oracle is zero-based row 112, **0x3f805790 → 0x3f80578f**, −1 FP32 ULP. Both label and sigma streams are byte-identical to the historical device output. No exception allowance applies elsewhere.
* The original [flat runner](../pool/slot-02/e8_fullorbit_runner_rot_hybrid.cpp) and [packet runner](../release/slot-08/e8_fullorbit_runner_rot_hybrid.cpp) check 0x5A and boundary sentinels. Both replays had zero guard errors and no exceptions. Grouped scatter checks the entire 139,264-byte cache. The [previous packet canaries](../release/TABLES.md) cover Sorted within a single packet. Its N=8 flat output cannot span two interleaved packets without an ABI change.
* The [fresh diagnostic ledgers](ANALYZER.md) reconcile 42 register arguments, one raw UB pointer, six SIMD launch sites and one mutually exclusive drain report per build. No hot ALL barrier, VF spill or unresolved ordering issue was found. Raw reports remain intact.

## Environment and reproducibility

Repository revision 4a60ceb7b5a6caa927619e5a6568e0f6336c64af. Ascend 950PR, dav-3510, CANN 9.2.1, quay.io/ascend/vllm-ascend:v0.30.0-a5 pinned by image ID in [UNHOLD.json](UNHOLD.json). The [documented SDK stub](../../../docs/BUILD.md) prints Ascend950PR_9589 while CMake targets Ascend950PR_9599. The stock runs emitted a nonfatal /ascend/log directory warning. Per-job logs and final status were captured outside the container.

The [claim](claim.json) and [extension](extend.json) cover generation 11, slots 01 for stock LM4, 02 for prepared serving, 06 for Sorted and 07 for grouped scatter. No global lock or C++ edits. Unmodified CMake tests use the stock layout and full fixtures. [LM4 build](slot-01/build.log) used 8 AIC/16 AIV at runtime and [serving build](slot-02/build.log) used 28/56. The existing E8 encoders use the original 1C2V model, SHA-checked runners, strict comparison and bounded supervisor. [Cleanup](CENSUS.json) and [registry release](release.json) record no remaining owned jobs.

From this directory on Ubuntu-22.04, after obtaining fresh isolated leases and matching ELF admission, use [cpu.sh](cpu.sh), [build.sh](build.sh) and [build_serving.sh](build_serving.sh). Run `python3 -B lm4.py prefill_strip prefill_nz scatter`, `python3 -B serving.py`, and `python3 -B replay.py sorted` and `python3 -B replay.py scatter` on their respective slots. Keep fresh outputs separate from the historical directories. [gate.py](gate.py) and [reconcile.py](reconcile.py) can recheck the archived receipts and native files without a new launch. Native execution root is /home/dmin/work/e8_golden_20261214. The stock CMake notice about missing decode_real_ctx1055 concerns a separate decode suite.
