# E8 candidate selection · 14 December 2026

Frozen before simulation. See [grounding hashes](review/GROUNDING.json), [protocol](../TRACK1_SYNC.md), [cadence](../TRACK2_PIPES.md), [design](../SPEC.md) and [host study](../projection.json). Target is the pinned Wave 6 dav-3510 simulator configuration. A strip is 16 × 256 BF16 with 512 E8 labels.

| Build | Slot | Question | Changed work |
|---|---|---|---|
| Wave 6 | archived | How much does the combined redesign save? | S4 GM exchange, 64 SIMD columns, eight rank/sign passes |
| late | 01 | How fast is direct rotation with consolidated SIMD search and rank? | One BOOT wait after submitting independent Cube work, split-M R, SIMD20, inverse LUT |
| early | 01 | Does moving that wait change startup or slope? | Same direct source, BOOT before independent Cube work |
| p16 | 03 | Does moving the dense dot products to FP32 Cube pay for both transfers? | Late BOOT, AIV canonical Q to AIC L1, 16 projected columns back to AIV, four sparse SIMD columns and same inverse LUT |

01 serializes its two compile-time siblings to isolate BOOT placement. 02 builds one shared runner and freezes host inputs for both device slots. 03 has its own source, build, run and review artifacts so projection can advance independently. All are generation 8 leases with distinct native paths in Ubuntu-22.04. Each C++ change has a coder and a separate reviewer with inherited effort and at most two review passes before simulation. The orchestrator owns selection, leases, host checks, admission, measurement, analysis and handoff. No machine-wide lock. The legacy supervisor checks a literal slot01 name prefix. The lane label and volume paths identify the actual lease.

## Decisions

* Preserve Cube-only WHT via the four original unscaled Pi-transpose panels. Recycle the two 32 KiB L0B halves only after their consumers release them. Do not retain both a full rotation operand and a projection panel there.
* A single BOOT quorum precedes the first broadcast. Fixed local zero on both AIVs allows one live split-M delivery. Return R after its last read even if private state remains live. P16 must independently protect Q and score storage. Direct has no reverse Q transfer to credit. The logical recurring GM bytes are 8,192 in + 1,024 labels + 64 sigma = 9,280. The 32,768 saving excludes cold tables, status and host transfers.
* Compare 20 distinct tuples in first-occurrence order. Retain both 26 and 27. Dense projection omits 0, 2, 6, 18. Skip padded 64-column GEMM, extra vector WHT, software floating-point and SIMT changes. The single BF16 score proxy fails cosine on regular data. The two-part BF16 proxy exceeds the relative-error budget under stress. FP32 remains eligible for target tests.
* Use the exact 12 KiB inverse LUT instead of eight rank/sign passes. Use private pitches and skew only in aligned private storage. No skew on the fixed landing. Keep targeted vector joins, V to MTE3 ordering and 128-byte status lines. Audit emitted code and replay tails before admission.

## Decision rule

Each reviewed ELF runs serial 1C2V LOGOFF N=1,2,4,8 with guards and all three role completions. Include an odd tail and diagnostic FULLLOG for attribution. No long ladder. Compare (active8 − active4)/4 to 13,195.25. Active is last done minus earliest start. N=8 inclusive average and model total are different metrics. Require minimum row cosine ≥ 0.995 against the frozen BF16 quantized reconstruction and worst row relative L2 ≤ 1/128. Report word differences separately. On a zero reference row require a zero output. This interprets a BF16 quantum as relative reconstruction error. The host runner and an independent NumPy reconstruction both check. Device ticks exclude reference generation, simulator setup, host sync time and verification. Only the early versus late pair isolates one design choice. A trace can locate a changed bottleneck but cannot assign the total speedup uniquely to individual edits.
