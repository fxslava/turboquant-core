# Slot 02 common host runner review

**Iteration 1 PASS for isolated device verification.** The immutable native runner SHA-256 is eeb5467d4531f98b8f4249ffa4d5d19ddaec629a3a72ffab52e25e4dfce3ae02. WSL source SHA-256 3b54fe9040f0c9390bcb7ed607deede318584ad058316b83d4ac60983936cd02 agrees with the archived source and build receipt. ABI header agrees with Wave 6, SHA-256 cea4942683c3ed40534f44e540b7007c85bda8167a457099e2ef9206447a30cf.

I checked the source against Wave 6, the strict C++17 -O2 -Wall -Wextra -Werror build receipt, NEEDED entries for ascendcl, runtime_camodel, npu_drv_camodel and model_top, absence of runpath and absence of regex exports. CANN 9.2.1 and the pinned image match.

One launch keeps the argument ABI. N is one digit from 1 through 8. The launch requires an explicit positive 32-byte-aligned UB size at most 221184 B. Bind each run to the actual compiled extent. The former workspace pointer carries the exact 13824 B read-only auxiliary input. Guards and immutable snapshots include this buffer. Three distinct status lines give a checked progression census and earliest start to latest end. The runner reports phase timing separately.

The existing BF16 reconstruction, row cosine gate, label range, finite positive sigma, guard and exception checks remain. Maximum relative row L2 must also be at most 1/128. Mismatch counts are diagnostics. Require exit status zero in addition to the complete record because the final numeric assertions run after its emission. Device accuracy and timing remain runtime checks.
