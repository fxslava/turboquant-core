# Slot 03 independent review

**P16 v1 passes iteration 1 for isolated simulation.** The immutable shared object SHA-256 is 0dd516e98b437ea8977bced062eedfac59df71f86e2c0cab8be7fd49f0e9d3d2. Dynamic UB launch size is 99840 bytes. Source hashes match the strict pinned dav-3510 CANN 9.2.1 build receipt. SIMD VF stack reports give zero bytes. I checked the saved device disassembly and hashes against the WSL objects.

## ISA binding

The Cube code sets HF32 disabled. CTRL bit 46 is cleared at 0x1d4 and written back at 0x1e0. WHT stays on Cube, four MMAD.bf162f32 sites through 0x3e0 before scalar BOOT at 0x444. Q_FREE priming is on MTE1 after BOOT. The first R FIX to UB is at 0x484.

In the first AIV send, Q_FREE scalar wait at 0x10a8 precedes the V_MTE3 set and wait. MOV_UB_TO_L1 at 0x10e0 uses UB 41344 and L1 148096 + (lane << 13), block length 256 units, one transfer per leg. MTE3 publishes Q_READY at 0x10ec. The AIC MTE1 wait, b32 Q capture and return are at 0x4cc, 0x4d0 and 0x4d8. The nontransposed b32 L0B load at 0x500 uses the 512 B weight panel at L1 131104. The X5 MMAD descriptor has low word 0x10008200 for M=512 K=8 N=16. Native MMAD.f322f32 is at 0x528, FIX wait at 0x550, split FIX_L0C_TO_UB.f32 at 0x560, READY broadcast at 0x568. The final FREE wait at 0x56c is on the FIX FIFO. These offsets are the first singleton path, not runtime instruction counts.

## Storage and dependencies

The AIC storage extents in bytes are 181248 L1, 49152 L0A, 65536 L0B and 98304 L0C. P borrows a released 512 B prefix of the selected 32768 B half with the same M_MTE1 and MTE1_M ownership as R. No simultaneous extra L0B reservation. The K8 b32 operands are one K plane, 32 A fractals and one B fractal. Physical K padding or lane reversal would invalidate this binding and must be checked by the N=1 result.

One UB allocator holds both kinds of landing at zero, snapshots, 1056 B SoA rows, two packed Q and permutation slots with 8224 B strides, two top-two slots with 2080 B strides, two 576 B output slots, temporaries, compact lookup and canonical scratch. The live end 98944 leaves 896 B. Four 64-query batches preserve per-slot signs, permutations and two leading magnitudes until P selection and recovery. V returns R after snapshot and P after the fourth selection join. Query frees use IDs 4+s, ready uses 2+s. Each pair of AIV writes precedes Q capture. All packed and result writes have separate local return credits. V_MTE3 guards query and GM copies. No SIMT or ALL barrier in steady state.

The source phases match the tagged payload sequence in the [host schedule proof](../../check_schedule.py). For N=1 only R0 and P0 run. For N>=2 R0 R1 precede paired Pj R(j+2) deliveries with a final singleton pair when odd, followed by two projections. Raw input lookahead and panel issue differ in granularity from the host abstraction but retain ownership edges. The terminal AIV waits include both Q_FREE and local MTE3 returns, followed by scalar joins. Three distinct status lines are 128 B apart with DCCI.

[Host replay](score_replay.py) executes the interleave and de-interleave argument schedules read from e8_projection.h on integer lane identities. It recomputes 16 dense and four sparse compact columns from frozen normalized rows and actual auxiliary bytes. [Results](score_replay.json) give zero channel and label mismatches across 4096 queries. NumPy FP32 and FIFO checks do not model target timing, finite queues or Cube rounding. Use guarded simulation records for acceptance.
