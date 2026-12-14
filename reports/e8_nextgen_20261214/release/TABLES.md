# Sorted and scatter evidence ledger

Each row links to one supervised serial 1C2V CAModel launch. The archived Sorted runs used separate output streams. Other runs used the full guarded packet allocation. Wall excludes runner oracle preparation. Device is the timed runtime interval. CPU fixture creation occurred separately. Repeated launches reuse their fixture. Contiguous controls reuse the scatter oracle. Archive preparation is recorded in [HOST.json](../pool/HOST.json). All rows passed guard, label and reconstruction checks. FP32 sigma differs only at row 112 of N=8 by −1 ULP.

| Variant | Case | Mode | N | Active | Total | Wall s | Device s | Runner prep ms | CPU oracle ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| sorted | [archive](../polish/results/sorted/sorted-n1-primary-20261214T075134Z/RESULT.json) | LOGOFF | 1 | 16,232 | 20,436 | 7.2871 | 5.6268 | 1.968 | shared |
| sorted | [archive](../polish/results/sorted/sorted-n1-trace-20261214T075413Z/RESULT.json) | FULLLOG | 1 | 16,232 | 20,435 | 7.4636 | 5.5780 | 1.992 | shared |
| sorted | [archive](../polish/results/sorted/sorted-n2-primary-20261214T075142Z/RESULT.json) | LOGOFF | 2 | 22,707 | 27,584 | 12.4397 | 10.8232 | 1.360 | shared |
| sorted | [archive](../polish/results/sorted/sorted-n2-trace-20261214T075420Z/RESULT.json) | FULLLOG | 2 | 22,707 | 27,527 | 11.8233 | 10.0453 | 1.738 | shared |
| sorted | [archive](../polish/results/sorted/sorted-n3-primary-20261214T075254Z/RESULT.json) | LOGOFF | 3 | 29,720 | 34,759 | 16.2879 | 14.4623 | 1.372 | shared |
| sorted | [archive](../polish/results/sorted/sorted-n4-primary-20261214T075154Z/RESULT.json) | LOGOFF | 4 | 34,869 | 39,873 | 21.1033 | 19.4523 | 1.495 | shared |
| sorted | [archive](../polish/results/sorted/sorted-n4-trace-20261214T075432Z/RESULT.json) | FULLLOG | 4 | 34,869 | 39,823 | 20.5611 | 18.7515 | 1.586 | shared |
| sorted | [archive](../polish/results/sorted/sorted-n5-primary-20261214T075310Z/RESULT.json) | LOGOFF | 5 | 41,406 | 46,407 | 24.0008 | 22.1516 | 1.810 | shared |
| sorted | [archive](../polish/results/sorted/sorted-n8-primary-20261214T075216Z/RESULT.json) | LOGOFF | 8 | 59,341 | 64,198 | 38.1983 | 36.3294 | 1.575 | shared |
| sorted | [archive](../polish/results/sorted/sorted-n8-trace-20261214T075334Z/RESULT.json) | FULLLOG | 8 | 59,341 | 64,209 | 38.1951 | 36.2158 | 1.919 | shared |
| scatter | [scatter1](results/scatter/scatter-n1-primary-20261214T080818Z/RESULT.json) | LOGOFF | 1 | 16,607 | 21,409 | 7.4567 | 5.8008 | 2.246 | 1.413 |
| scatter | [contiguous1](results/scatter/scatter-n1-primary-contiguous1-20261214T081319Z/RESULT.json) | LOGOFF | 1 | 16,611 | 21,410 | 7.1828 | 5.1062 | 2.785 | reused |
| scatter | [scatter1](results/scatter/scatter-n1-trace-20261214T081021Z/RESULT.json) | FULLLOG | 1 | 16,607 | 20,956 | 7.1146 | 5.4205 | 1.568 | 1.413 |
| scatter | [scatter2](results/scatter/scatter-n2-primary-20261214T080826Z/RESULT.json) | LOGOFF | 2 | 23,169 | 28,292 | 12.1821 | 10.4810 | 2.241 | 2.424 |
| scatter | [contiguous2](results/scatter/scatter-n2-primary-contiguous2-20261214T081327Z/RESULT.json) | LOGOFF | 2 | 23,225 | 27,920 | 10.5165 | 8.5589 | 1.632 | reused |
| scatter | [scatter2](results/scatter/scatter-n2-trace-20261214T081029Z/RESULT.json) | FULLLOG | 2 | 23,169 | 27,795 | 11.3753 | 9.5817 | 1.828 | 2.424 |
| scatter | [odd](results/scatter/scatter-n3-primary-odd-20261214T081121Z/RESULT.json) | LOGOFF | 3 | 29,473 | 33,956 | 15.2261 | 13.4488 | 1.430 | 3.037 |
| scatter | [scatter4](results/scatter/scatter-n4-primary-20261214T080838Z/RESULT.json) | LOGOFF | 4 | 35,404 | 40,826 | 21.4532 | 19.6753 | 2.788 | 5.343 |
| scatter | [contiguous4](results/scatter/scatter-n4-primary-contiguous4-20261214T081337Z/RESULT.json) | LOGOFF | 4 | 35,342 | 41,123 | 19.4112 | 17.5735 | 3.031 | reused |
| scatter | [markers](results/scatter/scatter-n4-primary-markers-20261214T081101Z/RESULT.json) | LOGOFF | 4 | 35,378 | 40,401 | 19.2621 | 17.5372 | 1.596 | 3.695 |
| scatter | [scatter4](results/scatter/scatter-n4-trace-20261214T081040Z/RESULT.json) | FULLLOG | 4 | 35,404 | 40,286 | 20.8015 | 18.9998 | 1.411 | 5.343 |
| scatter | [scatter8](results/scatter/scatter-n8-primary-20261214T080900Z/RESULT.json) | LOGOFF | 8 | 59,232 | 64,326 | 39.0146 | 37.2245 | 1.498 | 14.046 |
| scatter | [contiguous8](results/scatter/scatter-n8-primary-contiguous8-20261214T081357Z/RESULT.json) | LOGOFF | 8 | 59,064 | 64,726 | 37.2862 | 35.5208 | 2.071 | reused |
| scatter | [scatter8](results/scatter/scatter-n8-trace-20261214T080939Z/RESULT.json) | FULLLOG | 8 | 59,232 | 64,287 | 42.4751 | 40.7993 | 2.006 | 14.046 |
| sorted | [regular1](results/sorted/sorted-n1-primary-regular1-20261214T080942Z/RESULT.json) | LOGOFF | 1 | 16,241 | 20,468 | 7.4616 | 5.8354 | 1.235 | 2.372 |
| sorted | [first](results/sorted/sorted-n1-stat-first-20261214T081541Z/RESULT.json) | STAT | 1 | 16,216 | 21,183 | 7.1856 | 5.4798 | 2.489 | 2.174 |
| sorted | [edge](results/sorted/sorted-n1-trace-edge-20261214T080836Z/RESULT.json) | FULLLOG | 1 | 16,217 | 20,756 | 7.3403 | 5.6557 | 1.761 | 1.283 |
| sorted | [first](results/sorted/sorted-n1-trace-first-20261214T080813Z/RESULT.json) | FULLLOG | 1 | 16,216 | 21,171 | 7.2062 | 5.4723 | 2.127 | 2.174 |
| sorted | [last](results/sorted/sorted-n1-trace-last-20261214T080828Z/RESULT.json) | FULLLOG | 1 | 16,227 | 20,930 | 7.6621 | 6.0502 | 1.504 | 2.079 |
| sorted | [middle](results/sorted/sorted-n1-trace-middle-20261214T080820Z/RESULT.json) | FULLLOG | 1 | 16,217 | 20,867 | 8.0927 | 6.3446 | 2.560 | 1.198 |
| sorted | [next](results/sorted/sorted-n1-trace-next-20261214T080844Z/RESULT.json) | FULLLOG | 1 | 16,230 | 20,461 | 8.3197 | 6.5156 | 1.965 | 1.190 |
| sorted | [tie](results/sorted/sorted-n1-trace-tie-20261214T080852Z/RESULT.json) | FULLLOG | 1 | 16,178 | 20,727 | 7.5120 | 5.7405 | 1.898 | 1.980 |
| sorted | [zero](results/sorted/sorted-n1-trace-zero-20261214T080900Z/RESULT.json) | FULLLOG | 1 | 16,169 | 21,034 | 7.5647 | 5.8541 | 1.647 | 1.297 |
| sorted | [regular2](results/sorted/sorted-n2-primary-regular2-20261214T080950Z/RESULT.json) | LOGOFF | 2 | 22,668 | 27,560 | 12.6185 | 10.9523 | 1.659 | 2.428 |
| sorted | [depth](results/sorted/sorted-n2-trace-depth-20261214T080908Z/RESULT.json) | FULLLOG | 2 | 22,678 | 27,558 | 12.1704 | 10.4823 | 1.605 | 4.476 |
| sorted | [regular4](results/sorted/sorted-n4-primary-regular4-20261214T081002Z/RESULT.json) | LOGOFF | 4 | 34,812 | 39,815 | 20.9844 | 19.3093 | 1.691 | 7.142 |
| sorted | [wrap](results/sorted/sorted-n4-trace-wrap-20261214T080920Z/RESULT.json) | FULLLOG | 4 | 34,830 | 39,645 | 22.0231 | 20.3544 | 1.609 | 6.807 |

## FULLLOG census for block 0

Each role shows unique CCU issue identities / popped records / retired records / matched local SET and WAIT pairs. The streams cover different event classes. Each JSON contains counts by opcode and pipeline, including RV records, each local generation as [generation, SET pop, SET retirement, WAIT pop, WAIT retirement], and cross-core operand lists as [popped, retired]. Empty channels mean the stream had no such record. Label deltas use the later of the two label retirements per strip.

| Trace | AIC | AIV0 | AIV1 | Paired label deltas |
|---|---|---|---|---|
| [scatter-n1-trace-20261214T081021Z](full_log/scatter-n1-trace-20261214T081021Z.json) | 245 / 246 / 246 / 23 | 1093 / 8802 / 8778 / 24 | 1093 / 8802 / 8778 / 24 | — |
| [scatter-n2-trace-20261214T081029Z](full_log/scatter-n2-trace-20261214T081029Z.json) | 353 / 354 / 354 / 40 | 2032 / 17449 / 17401 / 45 | 2032 / 17449 / 17401 / 45 | 6476 |
| [scatter-n4-trace-20261214T081040Z](full_log/scatter-n4-trace-20261214T081040Z.json) | 522 / 523 / 523 / 68 | 3538 / 34371 / 34275 / 85 | 3538 / 34371 / 34275 / 85 | 6800, 6271, 5810 |
| [scatter-n8-trace-20261214T080939Z](full_log/scatter-n8-trace-20261214T080939Z.json) | 823 / 824 / 824 / 124 | 5586 / 67251 / 67059 / 165 | 5586 / 67251 / 67059 / 165 | 6676, 6401, 5559, 6399, 5646, 6343, 5649 |
| [sorted-n1-trace-20261214T075413Z](full_log/sorted-n1-trace-20261214T075413Z.json) | 245 / 246 / 246 / 23 | 1085 / 8794 / 8770 / 24 | 1085 / 8794 / 8770 / 24 | — |
| [sorted-n1-trace-edge-20261214T080836Z](full_log/sorted-n1-trace-edge-20261214T080836Z.json) | 245 / 246 / 246 / 23 | 1085 / 8794 / 8770 / 24 | 1085 / 8794 / 8770 / 24 | — |
| [sorted-n1-trace-first-20261214T080813Z](full_log/sorted-n1-trace-first-20261214T080813Z.json) | 245 / 246 / 246 / 23 | 1085 / 8794 / 8770 / 24 | 1085 / 8794 / 8770 / 24 | — |
| [sorted-n1-trace-last-20261214T080828Z](full_log/sorted-n1-trace-last-20261214T080828Z.json) | 245 / 246 / 246 / 23 | 1085 / 8794 / 8770 / 24 | 1085 / 8794 / 8770 / 24 | — |
| [sorted-n1-trace-middle-20261214T080820Z](full_log/sorted-n1-trace-middle-20261214T080820Z.json) | 245 / 246 / 246 / 23 | 1085 / 8794 / 8770 / 24 | 1085 / 8794 / 8770 / 24 | — |
| [sorted-n1-trace-next-20261214T080844Z](full_log/sorted-n1-trace-next-20261214T080844Z.json) | 245 / 246 / 246 / 23 | 1085 / 8794 / 8770 / 24 | 1085 / 8794 / 8770 / 24 | — |
| [sorted-n1-trace-tie-20261214T080852Z](full_log/sorted-n1-trace-tie-20261214T080852Z.json) | 245 / 246 / 246 / 23 | 1085 / 8794 / 8770 / 24 | 1085 / 8794 / 8770 / 24 | — |
| [sorted-n1-trace-zero-20261214T080900Z](full_log/sorted-n1-trace-zero-20261214T080900Z.json) | 245 / 246 / 246 / 23 | 1085 / 8794 / 8770 / 24 | 1085 / 8794 / 8770 / 24 | — |
| [sorted-n2-trace-20261214T075420Z](full_log/sorted-n2-trace-20261214T075420Z.json) | 353 / 354 / 354 / 40 | 2024 / 17441 / 17393 / 45 | 2024 / 17441 / 17393 / 45 | 6591 |
| [sorted-n2-trace-depth-20261214T080908Z](full_log/sorted-n2-trace-depth-20261214T080908Z.json) | 353 / 354 / 354 / 40 | 2024 / 17441 / 17393 / 45 | 2024 / 17441 / 17393 / 45 | 6586 |
| [sorted-n4-trace-20261214T075432Z](full_log/sorted-n4-trace-20261214T075432Z.json) | 522 / 523 / 523 / 68 | 3509 / 34342 / 34246 / 85 | 3509 / 34342 / 34246 / 85 | 6704, 6225, 5775 |
| [sorted-n4-trace-wrap-20261214T080920Z](full_log/sorted-n4-trace-wrap-20261214T080920Z.json) | 522 / 523 / 523 / 68 | 3509 / 34342 / 34246 / 85 | 3509 / 34342 / 34246 / 85 | 6796, 6322, 5609 |
| [sorted-n8-trace-20261214T075334Z](full_log/sorted-n8-trace-20261214T075334Z.json) | 823 / 824 / 824 / 124 | 5519 / 67184 / 66992 / 165 | 5519 / 67184 / 66992 / 165 | 6539, 6453, 5606, 6374, 5497, 6376, 5675 |
