# Per-variant measurements

Active / total CAModel ticks. Each cell is one LOGOFF run. N=3 and N=5 are odd-tail checks. The first row uses the archived [Direct late run](../pool/MEASUREMENTS.json).

| Variant | N=1 | N=2 | N=4 | N=8 | Marginal | Tick reduction | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct late | 19,236 / 24,367 | 30,418 / 35,443 | 54,004 / 59,080 | 98,851 / 103,649 | 11,211.75 | 0.00% | Reference |
| Norm | 16,834 / 21,466 | 24,557 / 29,054 | 39,355 / 44,030 | 68,308 / 72,885 | 7,238.25 | 35.44% | ITERATE |
| Cluster | 18,707 / 22,560 | 30,287 / 35,226 | 53,540 / 58,290 | 100,300 / 104,805 | 11,690.00 | -4.27% | PRUNE |
| Combined | 16,682 / 20,037 | 26,161 / 29,990 | 44,789 / 48,904 | 83,085 / 87,040 | 9,574.00 | 14.61% | PRUNE |
| Balanced | 16,673 / 20,707 | 26,456 / 30,888 | 45,171 / 49,501 | 81,882 / 86,621 | 9,177.75 | 18.14% | PRUNE |
| Drain | 16,833 / 21,172 | 24,556 / 29,226 | 39,354 / 43,815 | 68,307 / 73,191 | 7,238.25 | 35.44% | KEEP control |
| Sorted | 16,232 / 20,436 | 22,707 / 27,584 | 34,869 / 39,873 | 59,341 / 64,198 | 6,118.00 | 45.43% | KEEP |

## Odd tails and same-ELF traces

All FULLLOG active spans agree with their primary. Raw model totals may differ. The original reference has no archived N=2 or N=4 trace in this comparison.

| Variant | Primary 3 | Primary 5 | Trace 1 | Trace 2 | Trace 4 | Trace 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct late | 42,401 / 46,924 | 65,356 / 70,326 | 19,236 / 23,508 | — | — | 98,851 / 103,937 |
| Norm | 31,503 / 36,118 | 46,089 / 50,514 | 16,834 / 21,343 | 24,557 / 29,073 | 39,355 / 43,691 | 68,308 / 72,982 |
| Cluster | 41,702 / 45,986 | 65,309 / 69,654 | 18,707 / 22,408 | 30,287 / 34,377 | 53,540 / 57,912 | 100,300 / 104,757 |
| Combined | 35,713 / 39,446 | 54,265 / 58,509 | 16,682 / 20,211 | 26,161 / 29,780 | 44,789 / 49,099 | 83,085 / 87,453 |
| Balanced | 35,248 / 39,666 | 53,775 / 58,554 | 16,673 / 20,905 | 26,456 / 30,732 | 45,171 / 49,888 | 81,882 / 86,542 |
| Drain | 31,502 / 36,075 | 46,088 / 51,636 | 16,833 / 20,821 | 24,556 / 28,990 | 39,354 / 43,614 | 68,307 / 73,168 |
| Sorted | 29,720 / 34,759 | 41,406 / 46,407 | 16,232 / 20,435 | 22,707 / 27,527 | 34,869 / 39,823 | 59,341 / 64,209 |

## Interior AIV stage ticks

Mean lane interval between final label VFs ending at strips 2 through 6, indexed from zero. Ten samples per build. Norm includes sum, sqrt, reciprocal, refinement, sigma pack and query conversion. Restore recovers signed coordinates. Lookup includes rank and packing. Outside is interval minus total reported VF time. VF count is per AIV per strip.

| Variant | VFs | Snapshot | Norm | Sort | MIPS | Restore | Lookup | Outside | Interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Direct late](../pool/late-n8-analysis.json) | 22 | 523.4 | 3,999.1 | 1,841.0 | 2,232.0 | 1,093.4 | 1,228.6 | 443.6 | 11,361.1 |
| [Norm](norm-n8-analysis.json) | 18 | 527.0 | 1,907.5 | 1,345.4 | 1,663.3 | 634.0 | 752.3 | 396.8 | 7,226.3 |
| [Cluster](cluster-n8-analysis.json) | 10 | 567.6 | 3,984.1 | 2,440.0 | 2,999.3 | 521.8 | 775.4 | 180.2 | 11,468.4 |
| [Combined](combined-n8-analysis.json) | 6 | 525.5 | 1,883.8 | 2,490.9 | 2,945.8 | 512.6 | 864.2 | 125.2 | 9,348.0 |
| [Balanced](balanced-n8-analysis.json) | 14 | 543.5 | 1,911.0 | 1,187.7 | 1,864.5 | 2,430.5 | 777.1 | 335.4 | 9,049.7 |
| [Drain](drain-n8-analysis.json) | 18 | 527.0 | 1,907.5 | 1,345.4 | 1,663.3 | 634.0 | 752.3 | 396.8 | 7,226.3 |
| [Sorted](sorted-n8-analysis.json) | 18 | 351.3 | 1,729.1 | 590.0 | 1,557.2 | 627.6 | 759.4 | 413.0 | 6,027.6 |

Cluster and Combined use one VF per batch for sort through lookup. Within each fused VF, [attribute.py](attribute.py) partitions its reported duration at the last of eight permutation stores, winner store, last of eight coordinate scatter retirements, and VF retirement. Balanced uses that last scatter to split restore from lookup. These within-VF numbers include dispatch and latency up to each marker. Instructions can overlap. Use the fused sum for comparisons across implementations. Other rows use symbol-level VF durations directly.

| Variant | Paired label MTE3 interior deltas | AIV finish after Cube | N=8 active / 8 |
| --- | ---: | ---: | ---: |
| Direct late | 11,566 / 11,495 / 11,277 / 11,222 / 11,324 | 11,403 | 12,356.375 |
| Norm | 7,153 / 7,286 / 7,155 / 7,359 / 7,133 | 7,479 | 8,538.500 |
| Cluster | 11,491 / 11,911 / 11,133 / 11,238 / 11,633 | 12,160 | 12,537.500 |
| Combined | 9,215 / 9,280 / 10,168 / 9,087 / 9,177 | 9,340 | 10,385.625 |
| Balanced | 8,663 / 9,559 / 8,854 / 9,585 / 8,740 | 9,547 | 10,235.250 |
| Drain | 7,153 / 7,286 / 7,155 / 7,359 / 7,133 | 7,479 | 8,538.375 |
| Sorted | 6,453 / 5,606 / 6,374 / 5,497 / 6,376 | 6,051 | 7,417.625 |

## Wall time

Each LOGOFF cell shows **total supervised wall seconds / device synchronization seconds / host oracle load milliseconds**. Total includes process and runtime setup and cleanup. The synchronization interval begins after enqueue. Host validation, runtime setup and teardown are separately recorded in [TIMINGS.csv](TIMINGS.csv), including odd and FULLLOG runs. Post-close verification is nested in copyout and teardown. Wall times reflect concurrent host load.

| Variant | N=1 | N=2 | N=4 | N=8 |
| --- | ---: | ---: | ---: | ---: |
| Direct late | 9.123 / 7.036 / 5.612 | 14.224 / 12.527 / 1.507 | 24.059 / 22.244 / 1.457 | 44.458 / 42.632 / 2.071 |
| Norm | 7.552 / 5.634 / 1.510 | 11.790 / 10.031 / 1.754 | 23.034 / 21.238 / 1.940 | 45.517 / 43.765 / 1.962 |
| Cluster | 7.749 / 6.156 / 1.473 | 12.881 / 11.161 / 2.824 | 23.162 / 21.494 / 1.565 | 47.959 / 46.114 / 1.618 |
| Combined | 8.114 / 6.386 / 1.372 | 12.910 / 11.226 / 1.629 | 24.388 / 22.553 / 2.299 | 46.795 / 45.062 / 1.766 |
| Balanced | 8.235 / 6.510 / 2.291 | 13.535 / 11.808 / 2.193 | 23.512 / 21.769 / 2.202 | 41.662 / 39.994 / 1.707 |
| Drain | 7.989 / 6.242 / 1.808 | 12.580 / 10.920 / 1.952 | 23.073 / 21.251 / 1.415 | 44.523 / 42.699 / 1.643 |
| Sorted | 7.289 / 5.627 / 1.968 | 12.441 / 10.823 / 1.360 | 21.105 / 19.452 / 1.495 | 38.200 / 36.329 / 1.575 |

## Static audit

Frames are compiler property records including clones. V/P are peak vector and predicate register counts. Raw diagnostics give fatal / warning / info counts from the unsuppressed source scan. See [reconciliation](ANALYZER.md) and [reviews](review/README.md).

| Variant | UB bytes/AIV | Frames | V/P | Max stack B | ID range alerts | Raw diagnostics |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Direct late](baseline-analyzer.json.gz) | 58,368 | 110 | 20/8 | 0 | 10 | 94 / 59 / 2 |
| [Norm](norm-analyzer.json.gz) | 58,368 | 90 | 21/8 | 0 | 10 | 60 / 57 / 2 |
| [Cluster](cluster-analyzer.json.gz) | 58,368 | 50 | 32/8 | 0 | 10 | 94 / 54 / 2 |
| [Combined](combined-analyzer.json.gz) | 58,368 | 30 | 32/8 | 0 | 10 | 60 / 52 / 2 |
| [Balanced](balanced-analyzer.json.gz) | 58,368 | 70 | 21/8 | 0 | 0 | 49 / 56 / 2 |
| [Drain](drain-analyzer.json.gz) | 58,368 | 90 | 21/8 | 0 | 0 | 50 / 57 / 2 |
| [Sorted](sorted-analyzer.json.gz) | 58,368 | 90 | 21/8 | 0 | 0 | 50 / 56 / 2 |

## Executables

Every measured binary is bound to the reviewed SHA-256 digest in each run command.

* [Direct late](../pool/slot-01/source/tests/sim/kernel/e8_pipeline.cpp) · [ISA](../pool/slot-01/isa-late/isa.json) · [Build](../pool/slot-01/BUILD_RECEIPT.json) · `709d91d7bcca90a8d8586c64f8c3a5a2900ef3b9e8c1f5c77b2fa598909fa30c`
* [Norm](slot-01/source/tests/sim/kernel/e8_pipeline.cpp) · [ISA](slot-01/isa-norm/isa.json) · [Build](slot-01/BUILD_RECEIPT.json) · `8b30378f4f44a9e14e9899853542418d0a4ef605ec6b4e7333c881f80b59a9a8`
* [Cluster](slot-02/source/tests/sim/kernel/e8_pipeline.cpp) · [ISA](slot-02/isa-cluster/isa.json) · [Build](slot-02/BUILD_RECEIPT.json) · `4937291ef9c1f92a2b0cc76090a6a7d2468706b1174e22276a8d56338de9bdf8`
* [Combined](slot-03/source/tests/sim/kernel/e8_pipeline.cpp) · [ISA](slot-03/isa-combined/isa.json) · [Build](slot-03/BUILD_RECEIPT.json) · `f1048aa36dcc9941f00537596a3ade49e26129d8ecb2bfa1545091068efd82e5`
* [Balanced](slot-04/source/tests/sim/kernel/e8_pipeline.cpp) · [ISA](slot-04/isa-balanced/isa.json) · [Build](slot-04/BUILD_RECEIPT.json) · `3767e0deb2c6a66b89251df55bcd59d2b15d33b29fe2c602bda6f3ac461d12ba`
* [Drain](slot-05/source/tests/sim/kernel/e8_pipeline.cpp) · [ISA](slot-05/isa-drain/isa.json) · [Build](slot-05/BUILD_RECEIPT.json) · `95b739fa0e8662e06cfa40eb168073ecc7c6d1a23ba8acf9efd190fe6ef623b7`
* [Sorted](slot-06/source/tests/sim/kernel/e8_pipeline.cpp) · [ISA](slot-06/isa-sorted/isa.json) · [Build](slot-06/BUILD_RECEIPT.json) · `f6bda582eff98ebe0deac64c4018af818ab290530dd4df2760c57b028de20704`
