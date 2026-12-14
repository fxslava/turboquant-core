# Fresh encoder replay ledger

Each linked receipt records both role times and frozen runner identity. All rows passed. Wall time excludes the runner preparation column. Frozen fixture creation was offline.

| Case | N | Active | Total | Wall s | Device s | Runner prep ms | Min cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| [sorted](slot-06/golden-sorted-1-20261214T085722Z/RESULT.json) | 1 | 16,232 | 21,081 | 8.512 | 6.415 | 3.913 | 0.9999999999999999 |
| [sorted](slot-06/golden-sorted-2-20261214T085731Z/RESULT.json) | 2 | 22,707 | 28,367 | 13.619 | 11.772 | 2.019 | 0.9999999999999999 |
| [sorted](slot-06/golden-sorted-4-20261214T085744Z/RESULT.json) | 4 | 34,869 | 40,733 | 25.241 | 23.338 | 1.931 | 0.9999999999999999 |
| [sorted](slot-06/golden-sorted-8-20261214T085810Z/RESULT.json) | 8 | 59,341 | 64,374 | 47.877 | 45.965 | 1.899 | 0.9999999999999998 |
| [scatter](slot-07/golden-scatter-1-20261214T085722Z/RESULT.json) | 1 | 16,607 | 21,291 | 8.422 | 6.343 | 3.881 | 0.9999999999999999 |
| [scatter](slot-07/golden-scatter-2-20261214T085730Z/RESULT.json) | 2 | 23,169 | 27,926 | 13.737 | 11.841 | 1.922 | 0.9999999999999999 |
| [scatter](slot-07/golden-scatter-4-20261214T085744Z/RESULT.json) | 4 | 35,404 | 41,334 | 25.112 | 23.170 | 3.270 | 0.9999999999999999 |
| [scatter](slot-07/golden-scatter-8-20261214T085810Z/RESULT.json) | 8 | 59,232 | 64,250 | 48.380 | 46.391 | 2.642 | 0.9999999999999998 |

[LM4 prefill_strip](slot-01/lm4-prefill_strip-20261214T085906Z/RESULT.json) · [stdout](slot-01/lm4-prefill_strip-20261214T085906Z/console.log)

[LM4 prefill_nz](slot-01/lm4-prefill_nz-20261214T090101Z/RESULT.json) · [stdout](slot-01/lm4-prefill_nz-20261214T090101Z/console.log)

[LM4 scatter](slot-01/lm4-scatter-20261214T090323Z/RESULT.json) · [stdout](slot-01/lm4-scatter-20261214T090323Z/console.log)

[Prepared E8 scatter and decode](slot-02/serving-20261214T090102Z/RESULT.json)
