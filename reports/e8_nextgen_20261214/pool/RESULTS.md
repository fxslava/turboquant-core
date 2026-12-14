# E8 encoder candidate results · 14 December 2026

**Carry forward direct delivery with SIMD20 and exact lookup.** Late BOOT has the lowest marginal cost at **11,211.75 ticks/strip**, down 15.03% from Wave 6. Early BOOT is a near tie and finishes the eight-strip case 40 ticks sooner. Retain the FP32 Cube projection as a correct control. It costs 2,479.50 more ticks per added strip than late direct. No production path changed.

[Selection and allocation](MATRIX.md) · [Measured data](MEASUREMENTS.json) · [Trace chart](CADENCE.svg) · [Baseline](../../e8_pipeline_evolution_20261210/wave6/FINAL_REPORT.md)

## Primary measurements

One strip is 16 × 256 BF16, with two AIVs each encoding 256 E8 queries. One serial CAModel MIX_AIC_1_2 triplet, dav-3510, CANN 9.2.1, quay.io/ascend/vllm-ascend:v0.30.0-a5. The preserved Docker image ID begins 4f78ac408902. Every cell gives **active / total** model ticks with logging off. Active spans earliest role start to last role completion. The comparator is (active8 − active4) / 4. Each cell represents one run on the frozen regular prefix. No interpolated baseline N=2.

| Candidate | N=1 | N=2 | N=4 | N=8 | Marginal | vs Wave 6 | Active8 / 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wave 6 | 29,433 / 34,049 | — | 73,222 / 78,085 | 126,003 / 130,823 | 13,195.25 | reference | 15,750.375 |
| Direct late | 19,236 / 24,367 | 30,418 / 35,443 | 54,004 / 59,080 | 98,851 / 103,649 | 11,211.75 | −15.03% | 12,356.375 |
| Direct early | 19,101 / 23,321 | 30,257 / 35,026 | 53,899 / 58,803 | 98,811 / 103,905 | 11,228.00 | −14.91% | 12,351.375 |
| P16 late | 21,931 / 27,449 | 34,611 / 41,483 | 62,139 / 68,534 | 116,904 / 123,160 | 13,691.25 | +3.76% | 14,613.000 |

N=3 exercised the odd tail for all three builds. Active / total were 42,401 / 46,924 late, 42,402 / 47,246 early and 48,659 / 55,278 P16. N=5 exercised paired steady state into an odd tail for late direct (65,356 / 70,326) and P16 (76,096 / 82,401). N=1 tests the singleton drain. N=8 includes paired steady state and even drain. The lower P16 active8 than Wave 6 reflects a shorter overall run at this size. Its slope loses to Wave 6. The measurements do not establish silicon timing or long-run scaling.

## Accuracy and timing boundaries

**All tested outputs match Wave 6 device output byte for byte** on corresponding label and sigma prefixes. Against the frozen quantized BF16 reconstruction the minimum cosine rounds to 1.0, worst row relative L2 is zero, every label and every BF16 word agrees. N=8 has the same FP32 sigma discrepancy as Wave 6 at zero-based row 112 (−1 ULP). All three roles completed with the required counts, guards intact, zero reported exceptions, successful cleanup and no changes to the immutable auxiliary buffer. Cosine is measured against the quantized reconstruction, not the unquantized input. The gates are minimum cosine ≥0.995 and maximum relative row L2 ≤1/128. Equal BF16 words also satisfy a componentwise one-step bound.

[Fixture preparation](prepare.py) took 0.814 s including imports, all host checks and staging. Its reference recomputation took 0.032 s within that interval. [HOST.json](HOST.json) binds the fixture checksums. Per-run runner preparation loads staged data. Target ticks exclude that host work. Wall times below are seconds at N=8 with logging off. Synchronization is a host wall interval after launch and varies with host load. Verification sits inside copyout and teardown. Full phase records at every size are in [MEASUREMENTS.json](MEASUREMENTS.json).

| Candidate | Oracle load | Runtime setup | Device synchronization | Copyout and teardown | Verification within teardown |
|---|---:|---:|---:|---:|---:|
| Direct late | 0.002071 | 0.148115 | 42.632336 | 0.031689 | 0.001098 |
| Direct early | 0.001796 | 0.143289 | 42.477644 | 0.036605 | 0.000830 |
| P16 | 0.001743 | 0.152085 | 39.430521 | 0.033479 | 0.001383 |

## Critical path

![Measured stage composition and delivery retirements](CADENCE.svg)

For each lane, group retired VF commands between consecutive final label VFs ending at zero-based strips 2 through 6. Average the ten intervals as in [Track 2](../TRACK2_PIPES.md). Projection alternates delivery types, so a steady interval includes work from adjacent strips. The residual is elapsed interval minus summed vf_real_execute_time. It includes dispatch and dependencies. These command times and paired label retirements have different endpoints from the LOGOFF slope. Event spans may overlap and cannot be summed as stall penalties.

| Mean ticks per AIV | Wave 6 | Direct late | Direct early | P16 |
|---|---:|---:|---:|---:|
| Snapshot | — | 523.4 | 508.6 | 522.8 |
| Normalize, sigma pack, SoA | 2,622.6 | 3,999.1 | 3,987.4 | 3,963.0 |
| Canonical sort | 929.6 | 1,841.0 | 1,840.9 | 2,754.3 |
| MIPS | 4,512.8 | 2,232.0 | 2,236.4 | — |
| Q pack + P selection | — | — | — | 3,601.1 |
| Restore | 654.0 | 1,093.4 | 1,093.9 | 1,106.2 |
| Rank and pack or lookup | 3,745.2 | 1,228.6 | 1,228.9 | 1,231.1 |
| Outside VFs | 809.8 | 443.6 | 443.6 | 531.4 |
| Interval | 13,274.0 | 11,361.1 | 11,339.7 | 13,709.9 |

* **Where direct wins.** MIPS drops from 4,512.8 to 2,232.0 ticks. Lookup replaces initialization, rank/sign and label packing, taking 1,228.6 against 3,745.2. Together these groups save 4,797.4 ticks per interior VF interval. The measured interval improves by only 1,912.9. Snapshot and normalization/layout, sort and restore absorb much of the gain. The 1,514.4-tick divide and 1,841-tick canonical sort merit follow-up along with search. Changes in VF fusion and code layout limit finer causal claims.
* **Why the Cube projection loses.** The trace has 32 BF16 WHT MMADs and eight FP32 score MMADs. Each score MMAD retires 388 ticks after the later of the two Q writes. At strips 2–6 the score FIX retires 6,959–7,517 ticks before the first AIV READY wait retires. The consumer has other work. P16 pack and select together cost 3,601.1 ticks against 2,232.0 direct MIPS. Canonicalization adds a further 913.3 ticks. These two changes explain 2,282.4 of the 2,348.8 additional interior ticks. Moving arithmetic alone leaves more work on the limiting AIV path.
* **Why BOOT is secondary here.** Relative to earliest role start at N=1, early/late BOOT waits retire at 119/156 ticks, first MMAD at 6,470/6,470 and first rotation FIX at 6,975/6,975. Late submits four independent MMADs before the scalar wait. Early waits before Pi loads. No measurable first-delivery win in this pair. Late gains 16.25 ticks/strip in slope but loses 40 ticks in active8. A single pair does not establish a robust preference at that scale.
* **Ownership and cadence.** In late direct the interior R FIX arrives 10,263–10,713 ticks before the earliest corresponding AIV READY wait retires. The AIC finishes 11,403 ticks before the last AIV at N=8. P16 shortens that gap to 3,172 while stretching the vector cadence. AIC wait windows include queued work. Do not subtract them from the consumer path. The most useful next comparison is one change at a time to the direct AIV layout or VF grouping with identical BOOT and output protocol.

The five interior paired-label MTE3 deltas are 11,566 / 11,495 / 11,277 / 11,222 / 11,324 for [late](late-n8-analysis.json), 11,542 / 11,447 / 11,260 / 11,226 / 11,372 for [early](early-n8-analysis.json) and 13,783 / 13,638 / 13,476 / 13,726 / 13,962 for [P16](p16-n8-analysis.json). Each same-ELF N=8 FULLLOG active span agrees with its primary. FULLLOG totals are 103,937 / 103,717 / 123,145 respectively. The [late singleton](late-n1-analysis.json) and [early singleton](early-n1-analysis.json) traces also reproduce their primary active spans.

## What ran and how to audit it

* The [grounding manifest](review/GROUNDING.json) identifies the seven canonical skills, architecture and profile, input handoff and research records. [Slot 01](review/slot-01.md), [slot 02](review/slot-02.md) and [slot 03](review/slot-03.md) each passed independent review at iteration one. Both direct builds have identical AIV objects. Strict device and host receipts, ISA and review records are alongside the sources. The named micro-routines differ by operation, with tensor work in Cube or SIMD, flags and visibility joins in the schedule. VF-local store/load ordering remains. No SIMT path, extra WHT, software binary64, hot ALL barrier or Mode 4 reset.
* [Late direct](slot-01/source/tests/sim/kernel/e8_pipeline.cpp) and [early direct](slot-01/source-early/tests/sim/kernel/e8_pipeline.cpp) use 58,368 B dynamic UB per AIV. [P16](slot-03/source/tests/sim/kernel/e8_pipeline.cpp) uses 99,840 B. See the [P16 implementation](slot-03/README.md) for the labeled Q slots and 512-byte borrowed L0B panel. Direct has no Q transfer. Both deliver the full split-M rotation to local zero, reclaim it after snapshot and keep output credits independent. P16 returns score storage after the fourth selection join. Private strides are skewed, with 1,056 B SoA, 288 B direct prototypes, at least 256 B UB tail room, aligned DMA and disjoint 128 B DCCI lines. Recurring GM payload is 9,280 B/strip, down from 42,048 by removing the S4 GM exchange. This is logical payload accounting, excluding cold tables and diagnostics.
* [Direct host checks](slot-01/audit_direct.json) cover 5,403 rows including stress and all 56,881 inverse labels. [Lane checks](slot-03/LAYOUT.json) detect swapped halves and preserve padding. [Independent score replay](review/score_replay.json) matches all 4,096 regular queries on both paths. [FIFO replay](review/direct_graph.json) and the [projection proof](HOST.json) complement the simulator. The expanded stress set ran on the host only.
* [Runner](slot-02/e8_fullorbit_runner_rot_hybrid.cpp) and [launcher](run.py) bind a reviewed binary and guarded inputs, preserve the stock serial model and use the bounded per-container supervisor. [Results](results/) hold commands, stdout, receipts and copied output bytes. Raw instruction dumps stay at each receipt's native Ubuntu-22.04 path. [summarize.py](summarize.py) rechecks those copies against Wave 6. [attribute.py](attribute.py) reads raw logs with the archived per-build disassembly. [cadence.py](cadence.py) regenerates the chart. The launch script requires live owned leases and reviewed hashes. No shared lock, integration changes, serving tests or long strip ladder.

Generation 8 slots 01–03 are free. The [final census](CENSUS.json) found zero owned containers and zero matching runners and supervisors after 17 primary and five FULLLOG passes. [Lease release](release.json) followed this check.
