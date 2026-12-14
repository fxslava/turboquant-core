# Slot 01 independent review

**Late BOOT and early BOOT both pass iteration 1 for isolated simulation.**

| Variant | SHA-256 of libe8_candidate.so | Dynamic UB | First AIC BOOT wait |
|---|---|---:|---|
| late | 709d91d7bcca90a8d8586c64f8c3a5a2900ef3b9e8c1f5c77b2fa598909fa30c | 58,368 B | 0x398 after fourth MMAD at 0x388 |
| early | f4f6983666fbeb23904f22fbcd49d6686b6e67fc2848b89e90a9ceac2f584bc9 | 58,368 B | 0x1d0 before Pi load at 0x1f0 |

The only source difference is the EARLY_BOOT define. The vector object is identical, SHA-256 a84cacfae160d5b818e8fd43491b51ca10123e23238fdd8c09f2434f31648a40. Source hashes match the respective strict build receipts. I checked the dav-3510 CMake flags, pinned image, CANN 9.2.1, SIMD VF stack reports of zero bytes and the saved device disassemblies.

Both cube.dis files show four native BF16-to-FP32 MMADs before the first FIX_L0C_TO_UB.f32 at 0x3c0. One scalar BOOT wait dominates this FIX. The schedule uses one full M=16 split-M transfer at local zero, FIX READY broadcast, FIX reuse waits and terminal FIX wait. No GM relay or duplicate vector WHT. The vec.dis snapshot sequence shows V broadcast at 0x394, scalar wait at 0x3a0, DSB #2 at 0x41c then V return at 0x440. Later output stores at 0x1288 and 0x12a8 are protected separately by V_MTE3. No SIMT path. Local joins and UB visibility remain. Diagnostics are 128 B apart and cleaned with DCCI.

L1, L0A, L0B and L0C extents are 148480, 16384, 65536 and 32768 bytes. Two released 32768 B halves serve four WHT panels. UB has one dynamic allocator, 8224 B snapshot and 576 B output strides, 1056 B private SoA and 288 B prototype pitches. Prototype end is at most 57344, leaving at least 1024 B. GM data transfers have 32 B aligned addresses and lengths. Scalar code dispatches ring phases and handles control and status.

[Direct FIFO replay](direct_graph.py) manually expands both schedules for N=0 through 8. The [results](direct_graph.json) show 4038 nodes, 495 one-credit reuse and 514 ownership checks per N=8 case. Missing reuse wait is rejected. This checks unbounded FIFO dependencies and role retirement. Finite issue capacity and memory visibility require simulation.

[Compact scoring replay](score_replay.py) uses frozen normalized values, actual 64-wide GM prototypes, the parity correction in the SIMD source and the actual packed auxiliary fields. [Results](score_replay.json) give zero channel and label mismatches in 4096 queries. Device cosine, reconstruction error, guard census and measured timing belong to the simulation records. No performance inference from static opcode counts.
