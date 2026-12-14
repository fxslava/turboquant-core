# E8 Direct SIMD20 · late BOOT polish

**KEEP Sorted, slot 06.** The extra strip costs **6,118.00 active ticks**, a **45.43% reduction** from 11,211.75. Eight strips finish in 59,341 active ticks versus 98,851, down 39.97% including startup and drain. This is a regular-prefix CAModel result, with no silicon or serving claim.

[Complete comparison tables](TABLES.md) · [Timings and host phases](TIMINGS.csv) · [Metrics JSON](MEASUREMENTS.json) · [Candidate matrix](matrix.md) · [Independent reviews](review/README.md) · [Analyzer reconciliation](ANALYZER.md)

![Direct encoder performance by variant](COMPARISON.png)

## Candidate selection

| Build | Marginal ticks | Decision | Evidence |
|---|---:|---|---|
| Direct late | 11,211.75 | Reference | Original 22 retired VFs per lane and strip |
| Norm | 7,238.25 | ITERATE | Fusing normalization works. Resolve inherited terminal ID 5 reports before keeping. |
| Cluster | 11,690.00 | PRUNE | The four large encode VFs raise the slope 4.27% above Direct late. |
| Combined | 9,574.00 | PRUNE | Six VFs per strip, but the fused encode stage costs 2,335.75 extra marginal ticks versus Norm. |
| Balanced | 9,177.75 | PRUNE | Smaller sort stage, but grouped restore and lookup cost 3,207.6 interior ticks. |
| Drain | 7,238.25 | KEEP control | Only the five terminal set/wait IDs change from Norm. Active time falls by exactly one tick at each primary N=1,2,4,8. |
| Sorted | **6,118.00** | **KEEP** | Isolates canonical sorting on Drain. A further 15.48% reduction with identical labels, sigma and reconstruction. |

The marginal metric is (active8 − active4) / 4. For Sorted that is (59,341 − 34,869) / 4. The inclusive average is 7,417.625. Active is earliest role start to last role completion. Model total includes work outside that envelope. Each table cell is one run. The same-ELF trace provides a second check of the active envelope.

## What changed

**Normalization.** [NormalizeSchedule](slot-06/source/e8_normalize.h) keeps the 16-chunk accumulation order, four pairwise reductions, zero-scale fallback and native high-precision FP32 sqrt/divide. The SIMD function packs eight sigmas before reciprocal evaluation, keeps scale and reciprocal in registers and runs the existing two-FMA refinement. It scatters the result directly to the 1,056 B private planes. This avoids writing and reading an 8,192 B normalized array on each AIV and removes the separate reciprocal spill to UB. The sum buffer and private rotation snapshot remain. Only one normalization VF retires per lane instead of five. The 32 old source divide calls already formed one emitted VF, so the change removes four retired VF boundaries.

**Canonical sort.** [CanonicalVF](slot-06/source/e8_codec.h) reads aligned consecutive vectors, takes magnitudes once and carries the axis and original sign. Eight alternating odd/even phases replace the serial exchange order. Both implementations have 28 strict adjacent comparisons. The new dependency order and elimination of repeated absolute values reduce work while preserving ties and signed-zero behavior. The [SIMD20 score](slot-06/source/e8_score.h), restore and inverse lookup stay separate. Only the codec header differs from Drain. The compiler emits one canonical function body instead of two. Timing includes layout and scheduling effects as well as instruction changes.

**Protocol.** [Cube](slot-06/source/e8_rot_cube.h) submits four BF16 WHT products before the initial Mode 2 wait and then uses full-M split FIX to byte zero in each UB. [The AIV schedule](slot-06/source/tests/sim/kernel/e8_pipeline.cpp) returns the landing after snapshot and a V to S join with UB visibility. A slot-specific MTE3 to V acquisition protects sigma and label reuse. V to MTE3 publication precedes both GM stores. Terminal local events use ID 0 on already drained routes. No P16, GM rotation relay, SIMT launch, scalar data loop, hot ALL barrier or Mode 4 reset. Recurring payload stays 8,192 B input + 1,024 B labels + 64 B sigma. The [layout](slot-06/source/e8_wave5_vector_layout.h) retains 58,368 B per AIV, 8,224 B and 576 B private strides with 32 B skew, 288 B prototypes, 1,024 B addressable tail beyond the full prototype pitches and 128 B DCCI status lines.

## Critical path

The [Sorted N=8 trace](sorted-n8-analysis.json) measures a 6,027.6-tick mean AIV interval against 11,361.1 on Direct late. Snapshot and normalization/layout fall from 4,522.5 to 2,080.4, canonical sorting from 1,841.0 to 590.0, SIMD20 from 2,232.0 to 1,557.2 and restoration plus lookup from 2,322.0 to 1,387.0. Another 413 ticks lie outside reported VF durations. Norm and SIMD20 together account for 54.52% of this new interval.

The AIVs still determine cadence. In strips 2–6, rotation FIX retires 4,318–4,935 ticks before the first AIV READY wait retires. Cube finishes 6,051 ticks before the last AIV. Paired label deltas alternate between shorter and longer intervals (6,453 / 5,606 / 6,374 / 5,497 / 6,376). Report the four-strip slope as the comparison and retain this variation when interpreting a single strip. These gaps are elapsed separations between events, not additive stall savings.

The overall result cannot be assigned solely to removing memory traffic. For example, Norm also changes time spent in the unchanged search functions. The smallest dispatch count belongs to Combined, which runs substantially slower than Sorted. Within fused commands the [retirement analysis](attribute.py) uses the permutation, winner and coordinate stores as boundaries. The [stage table](TABLES.md) documents those estimates. Sorted uses separate command timings for each stage.

## Correctness and reproducibility

* [Host validation](HOST.json) took 0.595 s including 0.014 s of oracle recomputation. It rechecked the frozen labels, sigmas, channels, reconstruction, all 56,881 inverse labels, padding and stable ordering. [Separate source checks](review/composition.json) exercised all binary sort inputs and every SoA address. The [FIFO model](fifo.json) covers all counts 0–8 and rejects a missing reuse wait on every schedule. These proofs have separate scopes from device execution.
* The baseline runner and fixtures are unchanged. The primary gate is cosine ≥0.995 against the quantized BF16 reconstruction with worst row relative L2 ≤1/128. All measured results round to cosine 1.0, have zero relative L2 and no changed BF16 words. Labels and FP32 sigma bytes equal the direct reference. The frozen host sigma at row 112 differs by the same −1 ULP on N=8. All 0x5A guards, adjacent sentinels, inactive bytes and input copies passed. All three role statuses completed and no simulator exceptions were reported.
* N=8 Sorted wall time was 38.200 s, including 1.575 ms of staged oracle loading, 0.153 s runtime setup and 36.329 s in device synchronization. Outer wall includes launch and supervisor cleanup. Host contention varies by slot. See [TIMINGS.csv](TIMINGS.csv) for every wall interval and LOGOFF/FULLLOG tick pair. Wall seconds are descriptive only.
* [Static checks](ANALYZER.md) retain the unsuppressed raw diagnostics. Sorted has 90 zero-stack SIMD reports, zero stack arguments, peak 21 vector and 8 predicate registers. The scanner still emits domain, dispatch and branch-pairing alerts. Independent source and ISA review, graph checks and guarded CAModel runs support the isolated candidate. Hardware validation remains open.
* [run.py](run.py) pins the runner, inputs, reviewed library and dynamic UB, then checks the primary and trace outputs. [summarize.py](summarize.py) revalidates the stored results. [tables.py](tables.py) and [chart.py](chart.py) regenerate the comparison from MEASUREMENTS.json. [Raw case receipts](results/) include paths to the native logs in Ubuntu-22.04. Only isolated experiment artifacts and the handoff changed.

All 36 primary and 24 same-ELF FULLLOG cases passed. Generation 9 [slots 01–06 were released](release.json) after a [zero census](CENSUS.json) of owned containers, runners and supervisors. No model is left running.
