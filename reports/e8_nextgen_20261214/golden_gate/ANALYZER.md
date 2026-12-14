# Source diagnostic disposition for the frozen E8 builds

**50 of 50 fatal reports reconciled per ELF. Zero unresolved fatal findings for these hashes.** The unsuppressed analyzer exited 1 on each rerun, with 50 fatal, 56 warning and two informational entries. The raw verdict remains unchanged. This decision covers these two binaries and reviewed schedules only. Recheck new source, flags, ABI and VF boundaries.

| Frozen build | Unsuppressed rerun | Item-by-item ledger |
|---|---|---|
| Sorted 06 | [raw](slot-06/raw.json.gz) | [50 entries](slot-06/findings.json) |
| Grouped scatter 07 | [raw](slot-07/raw.json.gz) | [50 entries](slot-07/findings.json) |

[Reconciliation script](reconcile.py) matches the complete fatal multiset by file, reported line, column, code, domain and message to the [Sorted](../polish/sorted-analyzer.json.gz) and [scatter](../release/review/scatter-analyzer.json.gz) archives. It checks hashes for the compiled sources and disassembly, the [reviewed instruction census](../release/review/audit.json), the [capacity-one model](../release/tokens.json), and all 17 [same-ELF traces](../release/TABLES.md). [Original rule analysis](../polish/ANALYZER.md) and [independent review](../release/review/README.md) give the supporting build evidence.

| Ledger basis | Raw class | Count per build | Why the finding is false here |
|---|---|---:|---|
| R | AKA1004 | 42 | The rule imposes a UB LocalTensor contract on RegTensor operands in vector register operations. The named values are registers in [normalization](../polish/slot-06/source/e8_normalize.h). The scan reports 22 there and repeats 20 through the including vector header. Actual UB gathers use a typed pointer and register destination. Normalization ISA includes VAND, VMULS, VDUPS, VSEL and VGATHER2. The ledger records example instruction offsets by family. Lowering may combine or eliminate source operations. |
| U | AKA1004 | 1 | At [ConsumeSchedule](../polish/slot-06/source/tests/sim/kernel/e8_pipeline.cpp) line 53 the code obtains a raw UB pointer from the already allocated arena. No separate VECCALC allocation occurs there. The compiled layout fits in 58,368 B with a 1,024 B tail, with matching host launch size. |
| V | AKA2012 | 6 | All six call sites select SIMD functions. A SIMT dim3 argument would change the call contract. The emitted vector code has 90 static VF sites and 90 matched V→S and UB DSB #2 joins. Each executing lane retires 18 ordinary VFs per strip. The original short-word opcode parser missed long VF encodings. The independent census reads both widths. |
| E | AKA2001 | 1 | The singleton and multi-strip drains are mutually exclusive. PhaseSchedule returns MTE3→V only after both stores. Slot zero has one prime plus ceil(N/2) returns, with the same number of waits including the final drain. Slot one is absent at N=1 and otherwise has one prime plus floor(N/2) returns. Both AIVs satisfy those counts with SET ≤ WAIT ≤ next SET on every generation observed. |

The [Sorted disassembly](../polish/slot-06/isa-sorted/vec.dis) and [scatter disassembly](../release/slot-07/isa-scatter/vec.dis) have identical SIMD bodies. The AIC object also matches. Both builds report zero VF stack arguments and frame bytes. Scalar stack references remain. No hot ALL barrier was found in the candidate or native ingress source. The V4 execution-start limitation affects claims of exact engine overlap. It does not invalidate the event ordering or the golden comparisons.

### Reproduce

From the repository root in PowerShell, use the local analyzer as follows. Keep the two nonzero exits with the reports. Compress the JSON outputs to raw.json.gz in each matching slot and run `python3 -B reconcile.py` from this report directory in Ubuntu-22.04.

```powershell
$tool = 'C:\ascend-kernel-analyzer\.venv\Scripts\ascend-analyze.exe'
$root = 'reports\e8_nextgen_20261214'
$env:PYTHONUTF8 = '1'
& $tool "$root\polish\slot-06\source" --chip ascend950pr --all-functions --format json -o "$root\golden_gate\slot-06\raw.json"
& $tool "$root\release\slot-07\source" --chip ascend950pr --all-functions --format json -o "$root\golden_gate\slot-07\raw.json"
```
