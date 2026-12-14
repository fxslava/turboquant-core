# Direct SIMD20 optimization matrix

Each slot uses one medium Coder paired with a high Reviewer. Generation 9 paths in Ubuntu-22.04 are rooted at /home/dmin/work/e8_polish_20261214. Source mirrors and review evidence are in this directory. One run at a time in each slot. All use the same immutable direct host executable, fixed auxiliary data and regular strip prefixes. This allows different slots to run in parallel without a host-wide lock. Timing comparisons use model ticks because overlapping simulations affect wall time.

| Slot | Variant | Purpose | Selection history |
|---|---|---|---|
| 01 | norm | Change normalization only | Moved sigma packing before reciprocal, used VL8 and eliminated the 32-byte predicate spill from the first compile. |
| 02 | cluster | Change only sort and encode grouping | Kept the stable odd-even network. Replaced an inner batch loop with four schedule calls to eliminate a 128-byte predicate frame. |
| 03 | combined | Measure interaction of both changes | Composed the two reviewed zero-stack versions verbatim. |
| 04 | balanced | Test smaller VF bodies after full grouping lost throughput | Keep odd-even sort and MIPS in distinct VFs. Fuse restore with lookup. Move terminal local event IDs into 0–3. |
| 05 | drain | Isolate the terminal ID fix on the leading normalization path | Use slot 01 arithmetic unmodified and only the five terminal ID changes from 04. |
| 06 | sorted | Separate the sort change from restore/lookup grouping | Combine the standalone canonical stage from 04 with the separate restore and lookup stages from 05. |

The two superseded compilations were statically pruned before CAModel. They are retained for spill analysis. Each measured variant runs LOGOFF 1, 2, 4 and 8, extra odd tails 3 and 5, and same-ELF FULLLOG 8, 1, 2 and 4. N=3 exercises the short odd branch. N=5 also traverses the paired body. Check all three role completions, 0x5A guard regions and adjacent sentinel words, inactive bytes, immutable inputs, byte-identical label and FP32 sigma prefixes against the prior direct run, and the BF16 quantized oracle. The minimum cosine gate is 0.995 and maximum row relative L2 is 1/128. This study additionally requires zero BF16 reconstruction word differences. No full-size ladder or serving-path change.

The pinned runtime is CANN 9.2.1 on dav-3510 in quay.io/ascend/vllm-ascend:v0.30.0-a5, Docker image ID sha256:4f78ac408902e0f63baf2294da86bfde62211788492cffb8f54026d9238214bc. The supervisor retains a historical container name prefix for compatibility. Actual lane labels and native paths identify the isolated slots. The fixed WHT, late quorum, credit ownership and GM contract follow the [direct reference](../pool/RESULTS.md).
