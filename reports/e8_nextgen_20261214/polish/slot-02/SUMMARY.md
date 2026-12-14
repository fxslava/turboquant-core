# Stable SIMD20 cluster, round 2

The strict build of 4937291ef9c1f92a2b0cc76090a6a7d2468706b1174e22276a8d56338de9bdf8 keeps 58,368 B per AIV. A four-batch VF loop had a 128 B frame and was set aside in rejected-loop. This build calls one VF per batch of 64, four times per AIV strip. All SIMD stack reports are zero. The VF schedule owns three local store-to-load fences, the outer schedule keeps V_S and UB joins and the output V_MTE3 dependency.

Each axis starts at 24672 + 1056 × axis + 256 × batch. All addresses are 32 B aligned. The 28 strict adjacent compare-exchanges preserve input order on ties. The sign flag uses value < 0, including clear for negative zero. Host stable.py passed 40,320 permutations and 390,625 signed and repeated input combinations including both zeros. The canonical magnitudes stay in registers through the original 20 score trees. Restore and exact lookup use the existing scratch ranges. No CAModel timing or output equivalence inferred.

## EncodeScheduleVF markers in isa-cluster/vec.dis

All addresses are hexadecimal. Each range shows the first and last matching instruction, allowing interleaved work.

| Entry | Permutation stores | Winner store | Fence | Restore scatters | Fence | Lookup gathers | Label store | Fence |
|---|---|---|---|---|---|---|---|---|
| 0x4300 | 45c0–464c | 53f4 | 53fc | 5424–55bc | 55c4 | 57a4–57dc | 57fc | 5800 |
| 0x5900 | 5bc0–5c4c | 69f4 | 69fc | 6a24–6bbc | 6bc4 | 6da4–6ddc | 6dfc | 6e00 |
| 0x8600 | 88c0–894c | 96f4 | 96fc | 9724–98bc | 98c4 | 9aa4–9adc | 9afc | 9b00 |
| 0x9c00 | 9ec0–9f4c | acf4 | acfc | ad24–aebc | aec4 | b0a4–b0dc | b0fc | b100 |
| 0xb200 | b4c0–b54c | c2f4 | c2fc | c324–c4bc | c4c4 | c6a4–c6dc | c6fc | c700 |
| 0xc800 | cac0–cb4c | d8f4 | d8fc | d924–dabc | dac4 | dca4–dcdc | dcfc | dd00 |
| 0xde00 | e0c0–e14c | eef4 | eefc | ef24–f0bc | f0c4 | f2a4–f2dc | f2fc | f300 |
| 0xf400 | f6c0–f74c | 104f4 | 104fc | 10524–106bc | 106c4 | 108a4–108dc | 108fc | 10900 |
