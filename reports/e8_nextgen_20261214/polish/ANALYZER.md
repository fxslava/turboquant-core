# Static analysis and verification

The raw source scan uses the local ascend-kernel-analyzer 0.1.0, Z3 and the ascend950pr profile. For each directory, run the following from the repository root, substituting the slot and variant. The baseline uses pool/slot-01/source. All source directories include the isolated tests/sim/kernel translation unit and the actual headers.

```powershell
$tool = 'C:\ascend-kernel-analyzer\.venv\Scripts\ascend-analyze.exe'
$dir = 'reports\e8_nextgen_20261214\polish'
& $tool "$dir\slot-05\source" --chip ascend950pr --all-functions --format json -o "$dir\drain-analyzer.json"
```

**The analyzer does not issue a clean verdict.** Its raw reports are retained with no suppressions. The independent [reviews](review/README.md), compiled role instructions and measured executions cover the following limitations.

| Diagnostic | Finding and disposition |
|---|---|
| AKA1004 | The checker applies UB tensor argument rules to Reg:: operations in SIMD functions, plus a VECCALC inference for a raw UB pointer. Review checked the single dynamic arena, typed register arguments, aligned DMA and disassembly. Register arithmetic is intentional. |
| AKA2001 | It counts the mutually exclusive singleton and multi-strip drains together and misses the slot-dependent set. [FIFO replay](fifo.json) expands both paths separately, including the earlier MTE3 to vector acquisition for fused normalization. An omitted cross-core reuse wait fails the negative control. |
| AKA2003 | Inherited event ID 5 on five terminal local pairs violates the analyzer's arch35 ID range. Slots 04–06 explicitly use 0 after prior drains on those routes. This removes all ten reports. Mode 2 cross-core IDs are separate. |
| AKA2012 | The analyzer expects SIMT dim3 on SIMD asc_vf_call sites. The reviewed functions are SIMD. BiSheng emits ordinary VF commands, confirmed by both vector traces. No SIMT launch or transition is involved. |
| AKA3002, AKA3010 | The scanner cannot resolve some raw bases, template offsets and event IDs. Bound them using the reviewed layout, generated ISA, explicit phase expansion and runtime completion checks. |
| AKA9003 | The standalone ABI header contains no kernel entry. |

The FIFO check is a manually transcribed model of the slot phases. It tests balanced tags, producer/consumer order, prevention of double sets and terminal joins for N=0…8. It does not model finite issue queues or prove memory visibility. Separate target tests check guards and outputs. The analyzer findings do not establish silicon correctness.
