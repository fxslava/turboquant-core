# Independent review for isolated simulation

The six listed builds pass the static review. All use 58,368 B of dynamic UB per AIV. Simulator measurements and numerical comparisons are separate gates.

| Candidate | Review | ELF SHA-256 | Zero-byte SIMD frames | Max V / P registers |
|---|---|---|---:|---:|
| [Norm](slot-01-norm.json) | 2 | `8b30378f4f44a9e14e9899853542418d0a4ef605ec6b4e7333c881f80b59a9a8` | 90/90 | 21 / 8 |
| [Cluster](slot-02-cluster.json) | 2 | `4937291ef9c1f92a2b0cc76090a6a7d2468706b1174e22276a8d56338de9bdf8` | 50/50 | 32 / 8 |
| [Combined](slot-03-combined.json) | 1 | `f1048aa36dcc9941f00537596a3ade49e26129d8ecb2bfa1545091068efd82e5` | 30/30 | 32 / 8 |
| [Balanced](slot-04-balanced.json) | 1 | `3767e0deb2c6a66b89251df55bcd59d2b15d33b29fe2c602bda6f3ac461d12ba` | 70/70 | 21 / 8 |
| [Drain](slot-05-drain.json) | 1 | `95b739fa0e8662e06cfa40eb168073ecc7c6d1a23ba8acf9efd190fe6ef623b7` | 90/90 | 21 / 8 |
| [Sorted](slot-06-sorted.json) | 1 | `f6bda582eff98ebe0deac64c4018af818ab290530dd4df2760c57b028de20704` | 90/90 | 21 / 8 |

[Build and ISA checks](check.py) reconcile local sources, native Ubuntu-22.04 sources, strict receipts, build logs, compiler flags, linked ELF, role objects and disassembly digests. The dav-3510 builds use the pinned image and CANN 9.2.1, O2, warnings as errors, contraction off, FTZ off and fast math off. [Norm 1](slot-01-norm-r1.json) spilled a predicate at 0x3fb8 and reloaded at 0x40b4. [Cluster 1](slot-02-cluster-r1.json) used four predicate slots in a 128 B frame. Both were safe for an isolated test with ordered stack accesses outside the live arena. Their successors eliminate this traffic. Frame counts are compiler report counts.

## Scheduling and storage

The first three Cube disassemblies match late BOOT byte for byte. All four emit the fourth BF16→FP32 MMAD at 0x388 before the single mode 2 BOOT wait at 0x398 and split-M FIX at 0x3c0. AIC owns all WHT work. L1/L0A/L0B/L0C extents remain 148480/16384/65536/32768 B. The 16×256 descriptor lands 8×256 FP32 values at zero per AIV. Each AIV returns the landing credit immediately after snapshot, V→S and UB visibility. No extra Cube projection, GM relay, scalar tensor loops, mode 4, hot ALL or SIMT. The same [FIFO argument](../../pool/review/slot-01.md) holds because only local work changes between return and output publication. In norm, combined and balanced the egress acquire moves earlier within that interval. Only an already queued prior MTE3 copy can delay it. Prologue, odd/even branches and terminal drain order remain unchanged.

Balanced changes only terminal drain IDs in Cube. The emitted M→S, MTE2→S and FIX→S pairs at 0xd14–0xd2c read X0=0 from 0xd08. AIV MTE3→S and V→S at 0x3564–0x3574 use X0=0 from 0x3560. Each route has a unique terminal pair, with the hot V→S joins on ID 3. Slot 0 traffic uses different routes. Cube transfer, compute and synchronization instruction order matches the reference. Snapshot release at 0x3f4 directly follows DSB #2 at 0x3f0. Output acquire at 0x404 precedes normalization. V→MTE3 set/wait at 0xe40/0xe54 precede stores at 0xec0/0xee4.

Balanced reuses the accepted norm machine words and original late MIPS machine words. The cluster network still executes 28 strict comparisons before storing eight magnitudes and eight permutation vectors in their original disjoint 2048 B regions. Separate V→S and UB joins precede MIPS, restore/lookup and subsequent reuse. All eight emitted restore/lookup bodies carry eight coordinate scatters followed by local store→load visibility before lookup and a second barrier after packed output.

Drain changes exactly ten source bytes from norm R2, replacing ID 5 with 0 in the five terminal set/wait pairs. The Cube disassembly matches balanced byte for byte. All nine emitted SIMD functions match norm R2, as does the vector event order. Snapshot release at 0x3f0 immediately follows DSB #2 at 0x3ec. Output acquire at 0x3f4 precedes normalization. V→MTE3 set/wait at 0xfa8/0xfbc precede the label and sigma stores at 0x1028/0x104c. X0 is set to 0 at 0x3cc0 before the terminal MTE3→S and V→S pairs at 0x3cc4–0x3cd4. As in balanced, neither route has a live ID 0 credit at entry to the drain.

Combined first path PCs are BOOT 0x384, READY wait 0x390, UB DSB 0x3e0, return 0x3e4, egress acquire 0x43c, V→MTE3 set/wait 0x8cc/0x8d8 and stores 0x8dc/0x904. V→S and DSB #2 separate dependent VFs. Register helpers have no flags or barriers. Local barriers in VF schedules order reduction to normalization, permutation and channel writes to restore, and scattered coordinates to lookup. The disassemblies preserve those edges.

The two snapshot bases are 8224 and 16448 B. The 1056 B SoA and 288 B prototype pitches each advance one 32 B bank group modulo eight. Output slots are at 40544 and 41120, with 512 B labels, 32 B sigma and 32 B skew. Aux starts at 41696 and prototype storage at 55040. Even counting all eight prototype pitches leaves 1024 B addressable tail. Transfers retain 32 B alignment, with disjoint 128 B diagnostic lines and DCCI. The one-lane UB bound is 221184 B. Skew does not guarantee contention-free execution.

Sorted replaces just the canonical sort and helpers in drain's codec header with the balanced version. The sole canonical SIMD body matches balanced. The other seven bodies match drain, including standalone restore and lookup with separate V→S and UB joins. Cube still matches balanced. Vector event order matches drain. Snapshot release is at 0x3f0, output acquire at 0x3fc and V→MTE3 set/wait at 0x10a4/0x10b8 before stores at 0x1124/0x1144. Terminal vector pairs at 0x4078–0x4088 use X0=0. The number of static canonical bodies changes from two to one and scalar dispatch addresses shift. Timing differences between these builds can include compiler layout effects.

## Arithmetic

Norm preserves the 16-chunk accumulation, four pairwise reductions, zero-scale fallback, native precision sqrt and reciprocal, and original two-FMA refinement. VL8 writes lane 8r to sigma r. Cluster compares absolute values with strict adjacent exchanges while carrying original axis and sign from x < 0. Ties remain stable including signed zero. The compact 20 scores, prototype order, parity adjustment, strict winner policy and lookup arithmetic are unchanged.

[Independent comparison](composition.py) found all [12 combined SIMD functions](composition.json) identical through SEND to the corresponding accepted component, excluding linker padding. All 256 binary patterns pass the extracted comparison network. The zero-one principle covers totally ordered finite magnitudes. The SoA scatter and aligned loads agree on all 2048 coordinates per lane. Static checks do not determine elapsed cycles or establish device sigma, labels or BF16 results.
