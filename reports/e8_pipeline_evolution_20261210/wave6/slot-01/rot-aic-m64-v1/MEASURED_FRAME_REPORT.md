# Wave 6 inverted hybrid CAModel results

The completed stock LOGOFF marginal active role-envelope cost was **13,195.25 ticks per strip**, 3,862.75 ticks (22.64%) below the matched active baseline of 17,058. The separately measured total-model marginal is 13,184.5 ticks/strip; it is not compared with the active baseline. Every size reached cosine 1.0 against the frozen reconstructed-row reference with zero label mismatches and intact guards. Eight strips had one differing FP32 sigma word.

| Complete strips | LOGOFF active role envelope | LOGOFF model total | FULLLOG active role envelope | FULLLOG model total | Labels / sigma differences |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29,433 | 34,049 | — | — | 0 / 0 |
| 4 | 73,222 | 78,085 | 73,222 | 78,562 | 0 / 0 |
| 8 | 126,003 | 130,823 | 126,003 | 130,570 | 0 / 1 |

The adjacent-strip rule captures a small part of the observed overlap. In the eight-strip trace, simultaneous AIC rotation and both AIV search-frame envelopes occupy **22,357–24,140 unique interior ticks** when matched against any concurrent search strip. Matching only Search(t−1) gives **222–2,770 ticks**. Two BF16 MMADs for rotation strip 5 also retired on the same model ticks as nonmasked register-vector execution instructions on both AIVs, at 13,756 and 13,885. The trace establishes those same-tick retirements and bounds earlier execution starts.

## Complete frame bounds

The AIC frame begins at the raw MTE2 execution start and ends when the whole 16×256 FP32 Fixpipe write and both ready publications have retired. Each AIV frame begins at the execution start of its ready-gated 8,192-byte half-rotation DMA and ends at label MTE3 retirement. The trace exposes DMA FIFO pop and retirement. Each start is bounded by the readiness-clipped pop and retirement; the AIC bound starts from its raw DMA pop. These yield an outer possible interval and an inner guaranteed interval for each frame. Ratios divide conservative numerator and denominator bounds. AIV DMA returns precede label completion and only release GM ownership.

| Strips | Interior AIC unique ticks | Adjacent AIV0 | Adjacent AIV1 | Adjacent either | Adjacent both | Any AIV0 | Any AIV1 | Any either | Any both |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2,995–6,979 | 0–1,463 | 0–1,461 | 0–1,463 | 0–1,461 | 0–1,473 | 0–1,472 | 0–1,473 | 0–1,472 |
| 8 | 25,623–29,597 | 222–2,772 | 269–2,770 | 269–2,772 | 222–2,770 | 22,457–24,141 | 22,357–24,140 | 22,457–24,141 | 22,357–24,140 |

For eight strips the conservative frame-time ratio for both AIVs is 75.54–94.21% using any search index and 0.75–10.81% with adjacent indices. The JSON retains both pairwise intersections and unique unions, plus the sums across frames where overlapping AIC frames count separately.

| Strip count | Interior rotation t | AIC denominator ticks | Adjacent both numerator ticks | Any both numerator ticks | Searches observed retiring SIMD inside the guaranteed AIC frame |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 4 | 1 | 2,209–6,193 | 0–686 | 0–686 | — |
| 4 | 2 | 2,354–3,027 | 0–775 | 0–1,472 | — |
| 8 | 1 | 2,153–6,127 | 0–670 | 0–670 | — |
| 8 | 2 | 3,675–4,348 | 222–2,100 | 998–2,781 | i0 on both lanes |
| 8 | 3 | 3,977–4,647 | 0 | 1,859–3,642 | i0 on both lanes |
| 8 | 4 | 2,645–4,452 | 0 | 2,645–4,452 | i0 on both lanes |
| 8 | 5 | 2,611–4,581 | 0 | 2,611–4,581 | i0 on both lanes |
| 8 | 6 | 20,653–21,340 | 0 | 20,653–21,340 | i0 and i1 on both lanes |

At N=4, the four raw DMAs finish by tick 9,948, the first ready publishes at 10,260, and the first AIV half DMAs retire at 12,340 and 12,395. The strict interior AIC envelopes finish at 11,744. Both AIVs first retire SIMD during the terminal rotation frame, where seven ticks contain retirements from both lanes. At N=8 the AIC reaches rotation 6 while the AIVs still retire SIMD for search 0 and search 1, leads of six and five strips in the complete frames. The frame window can contain multiple commands and periods of waiting. Inside the Cube MMAD pop-to-retire windows, 15, 125 and 29 distinct ticks have retirements from both AIVs on rotation strips 4, 5 and 6 respectively. Engine occupancy durations remain bounded by the available events.

## Cold setup, dependency gaps and drain

| Event | N=4 ticks | N=8 ticks |
| :--- | ---: | ---: |
| Cold Pi DMA span, first pop to last retirement | 3,141–8,190 | 2,782–7,744 |
| Initial AIV0 / AIV1 ready wait, pop to release | 7,119 / 7,019 | 7,159 / 6,955 |
| Last AIC ready publication | 12,449 | 48,282 |
| Last read-return consumed by AIC | 48,238 | 100,591 |
| AIC terminal scalar END | 48,253 | 100,606 |
| Last paired label completion | 75,598 | 127,976 |

The second AIV ready wait spends thousands of ticks from pop to release while preceding work proceeds. It has zero late-signal exposure after that work, and later AIV ready waits release in two ticks. The return FIFO also shows long admission-to-retirement intervals for later waits already queued behind earlier epochs. The N=8 overwrite dependencies are tighter: Fix4 and Fix5 have zero ACK gap after the last MMAD and the previous Fix publication. Fix6 waits 17,982 ticks and Fix7 waits 13,498 ticks from those independently satisfied prerequisites to the second required read credit. The AIC joins its final four slot returns after publishing the last Fix. The AIVs keep searching and writing labels after their corresponding read credits, so those terminal AIC waits remain separate from label progress.

The successive paired-label intervals in the eight-strip FULLLOG case are 14,434, 13,085, 13,419, 13,240, 13,365, 13,143 and 14,428 ticks. The strictly interior intervals, with the first and last removed, span 13,085–13,419 ticks. The LOGOFF active role-envelope marginal is 13,195.25 ticks per strip. The primary total marginal comes from `(130823 − 78085) / 4`.

[Four-strip Gantt](CASE4_GANTT.svg) · [Four-strip events and bounds](CASE4_FRAME_METRICS.json) · [Eight-strip Gantt](CASE8_GANTT.svg) · [Eight-strip events and bounds](CASE8_FRAME_METRICS.json) · [Exact ISA bindings](FRAME_TRACE_MAP.json)
