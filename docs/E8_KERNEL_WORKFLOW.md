# E8 kernel workflow

Use this workflow for the `MIX_AIC_1_2` E8 prefill refactor in
[`routine_reshape_batch_pipeline.hpp`](../src/turboquant/ingress/native/routine_reshape_batch_pipeline.hpp).
The [refinement baseline](REFINEMENT_OF_E8_KERNELS.md) defines the buffer
and event rules, remediation checklist and V0–V5 acceptance gates.

## Current experiment: AIC rotation + symmetric dual-AIV search — 2026-12-11

The latest user pivot supersedes the Cube-search role assignment below. AIC performs BF16 `[16,256] x Pi-transpose` rotation with 128 KiB resident Pi in L1. Four on-chip N=64 panels reuse one L0A query load; one whole-strip Fixpipe writes FP32 rotation into an S=4 GM ring. Both AIVs each consume eight rows and run the verified Wave5 normalization, two fused refinements and register-resident FP32 M64-V search. No 512×64 score matrix crosses GM. Read-retired credits from both AIVs guard ring reuse; separate local events guard UB reuse and label writeback. Preserve MTE2 FIFO ordering for reuse and terminal return waits.

The completed one-triplet 1/4/8-strip experiment reports 29,433 / 73,222 / 126,003 active role-envelope ticks and cosine1.0 versus the frozen quantized reference. Four-to-eight marginal is 13,195.25 ticks/strip, versus Wave5's17,058. The first strip is slower than Wave5. See the [final report](../reports/e8_pipeline_evolution_20261210/wave6/FINAL_REPORT.md) for total ticks, sigma precision and exact scope. This is an isolated experiment; production integration and V1–V4 remain unrun.

For traces, use complete AIC raw-DMA→whole-Fixpipe/ready frames and both AIV ready/rotated-DMA→final-label frames. Report adjacent-strip and any-concurrent-strip intersections because the ring can run ahead. Distinguish frame occupancy from engine utilization. Missing DMA execution-start events require causal bounds from FIFO pop/retirement; do not claim exact utilization or zero stalls from a Gantt envelope. The measured eight-strip trace contains actual simultaneous MMAD/vector retirements and remaining ring-credit waits.

## Archived Cube-search pipeline rule — superseded by inverted roles

The prior Cube-search experiment used complete512-block/16-row strips, three or four GM input/output ring slots, and one logical ownership handoff per strip and stage. AIV0 exclusively rotated, normalized, sorted and packed strip t+1; AIC executed one continuous M512 search and whole-strip Fixpipe writeback for strip t with prototypes resident in L1/L0B; AIV1 exclusively applied frozen gains/bias and reconstructed strip t-1. Horizontal register reductions used contiguous64-score rows at288-byte UB pitch. Bounded consumer UB chunks streamed inside one owned GM strip. Its completed FP8 measurements and Gantts are preserved as diagnostic evidence; FP4 remained host-validated source without a device benchmark. Do not resume this design without a new request.

Measure completed one-triplet streaming1/4/8-strip workloads against the Wave5 M64-V marginal baseline of17058 ticks/strip. Define strip-indexed frames from raw MTE2 through producer MTE3/ready release, from AIC workspace MTE2 through full Fixpipe/ready release, and from consumer ready-wait release/score MTE2 through final label MTE3. For t=1..N-2, measure AIC(t) overlap with producer(t+1) and consumer(t-1), their union and triple intersection. Report exact frame endpoints, denominators, exposed AIC input waits, consumer Fixpipe waits and UB-reload gaps, plus cold start/drain and actual steady cadence. Include queued/in-flight and engine-active evidence separately. Grid scaling needs a matched grid baseline and core-count disclosure. Actual compiled Mode4 PCs/IDs and epochs must be recognized; parser absence is not zero stalls. Ring depth, target Gantt and isolated MMAD windows do not prove full-frame overlap, zero waits or a throughput win.

Admission uses the four hardware checks: strict target compile/link and zero VF stack, UB<=216KiB with32B skew; valid synchronization/visibility; safe bounds and tails; unchanged shared180-second watchdog with owned cleanup. Keep the shared supervisor and runtime entrypoint read-only. Isolate necessary workspace/caller extensions, preserve checked Session finalization before reporting clocks, and avoid host boilerplate admission gates. The numerical criterion remains minimum reconstructed-row cosine>=0.995 against the frozen Python quantized reference, with raw quality reported separately. See the [Wave6 evidence](../reports/e8_pipeline_evolution_20261210/wave6/FINAL_REPORT.md).

## Repository entry points

| Ascend micro-harness practice | TurboQuant Core application |
| --- | --- |
| A8/BF16 reshape-and-cache runners | Use `tq_prefill_sim` and `tq_prefill_nz_sim` as rotation/schedule controls and `test_live_write_sim` for current ingress smoke. Add the raw E8 canary on the shared MIX prefill path after approval. |
| KV4 / `LloydMaxKv4` oracle | Use the CPU E8 encoder and the sealed packet layout. Each D=256 row has 32 `uint16_t` labels and one FP32 scale, per head and plane. The serving scatter consumes already encoded data and can check packet placement. |
| CCE-free launch-header test | Reuse `turboquant_wave_protocol.hpp` and `test_contract_gates` in the host build. Check the same guard used by the E8 entry point. |
| Queue model and sync audits | Port the method to a Python model of the actual E8 schedule. Use the reshape trace census and wait-release audit as references and derive expected counts for E8's current routes, modes, parity and buffer generations. |

Use [the CANN 9.2.1 build guide](BUILD.md) and its WSL/container wrapper
for `dav-3510` and `SOC_VERSION=Ascend950PR_9599`. Under that documented
setup, these build the existing host and simulator controls:

```bash
bash scripts/wsl_docker.sh cmake -S /workspace/turboquant-core -B build-host \
  -DTQ_BUILD_KERNELS=OFF -DTQ_BUILD_E8_KERNELS=OFF
bash scripts/wsl_docker.sh cmake --build build-host --target test_contract_gates
bash scripts/wsl_docker.sh ./build-host/bin/test_contract_gates

bash scripts/wsl_docker.sh cmake -S /workspace/turboquant-core -B build-sim \
  -DRUN_MODE=sim -DSOC_VERSION=Ascend950PR_9599 \
  -DTQ_BUILD_KERNELS=ON -DTQ_BUILD_E8_KERNELS=ON
bash scripts/wsl_docker.sh cmake --build build-sim --target \
  tq_prefill_sim tq_prefill_nz_sim test_live_write_sim test_e8_serving_sim
```

`test_e8_serving_sim` builds the existing prepared-packet test. The raw E8
ingress row is currently gated in the production runner. Give the
prospective E8 canary an explicit case interface and record the implemented
target and replay commands in V5.

## Bounded development runs

1. **V0.** Build the shared guard in the host translation unit with
   `-Wall -Wextra -Werror`. Compile the actual device layout and event
   assertions for the intended architecture. Record project diagnostics and
   verify actual compiler flags.
2. **V1.** Build a Python capacity-one token model for AIC, AIV0 and AIV1,
   with one FIFO per engine and scalar dispatch that observes cross-core
   waits. Include mode-2 quorums, empty/short schedules, wrap and epilogue.
   Require controls that reject wrong pipe routing, duplicate SETs, missing
   initial credits, omitted drain before re-priming, and release before the
   last read or store. Report the modeled geometries and exploration bounds.
3. **V1 canary.** Compare one real strip per launch to an independent CPU
   E8 encode and packet oracle. Use exactly representable BF16 input and
   dyadic rotations/scales for the exact cases. Construct distinct K/V,
   head, row and group markers, and assert strictly increasing maxima of
   the active tiles in the oracle's rotation basis. Include a deterministic
   tie and a zero-vector case separately. Keep full cache allocations and
   use non-identity slot mappings with first, middle and last logical
   positions and first/last strips of a 64-row packet. Poison all inactive
   GM with a sentinel such as `0x7FC0BEEF` and snapshot the inputs.
   Check label and scale bytes, decoded BF16 (0 ULP), untouched outputs and
   both exterior guards. Use oracle mismatches to detect stray reads and
   canary comparisons to detect stray writes. Compare varied BF16
   reconstructs with the oracle at up to 1 BF16 ULP. Record maximum error
   and its location. The retained encoder reference records the
   input-basis conversion and CPU comparisons for the first 16 and 32 rows.
   [CPU encoder evidence](../reports/e8_final_20261126/REPORT.md#expanded-host-verification)
4. **V2/V3.** Use 16 tokens per strip and put the full test case inside one
   logical block. For depth 2 use 32 and 64 tokens per block (2 and 4 strips).
   For depth 4 use 64 and 128 tokens per block (4 and 8 strips). Use the same
   boundary and varied-input checks. A grid of 8 single-strip workers
   cannot exercise an 8-strip outer loop. The existing LM4
   `FrozenBatchGeometry` caps shares at six strips. Use a host-validated E8
   diagnostic entry that calls the real processing body to cover eight
   strips without altering the LM4 admission contract.
5. **V4.** Use the serialized CAModel lane and retain each case's own
   completion status and instruction dumps. Count dispatch and retirement
   by logical block, role, engine, opcode, route/ID and generation.
   Check SET/WAIT ordering and terminal markings. Match each cross-core
   wait release to its producer's completed work. Use engine execution
   start and completion ticks to calculate intersections. If a trace
   timestamps enqueue, use the execution trace for the start and mark
   overlap unverified when execution timestamps are unavailable. Use the
   same timing convention for the comparator and candidate. Report
   steady-state phase/strip intervals and intersecting MTE1, Cube and
   Fixpipe execution intervals, excluding startup and drain from the
   steady-state statistic. Include V/MTE3 overlap where claimed. Keep
   simulator ticks as model measurements.

## Evidence and approval

For V5, keep a report under `reports/` with the source revision, target,
build and replay commands, run IDs and trace paths. Record logical grid
width, strips per block, depths, per-role census, numerical and guard
results, the timed interval endpoints, and each gate's disposition.
Include the [scheduler-hypothesis retraction](REFINEMENT_OF_E8_KERNELS.md#63-retraction)
and record any additional retractions supported by the new evidence.
The historical 16- and 32-row raw E8 CAModel canaries timed out before the
first numerical comparison. Record fresh raw-ingress results against this
refactor before promotion.
[Historical integration and canary report](../reports/e8_final_20261126/REPORT.md)

After speed optimization, execute the
[final scale-out gate](REFINEMENT_OF_E8_KERNELS.md#65-final-post-optimization-scale-out-gate)
as a separate pass and append its results to V5. Until that point, the
CAModel development matrix is bounded to `N = 1`, `N = depth` and
`N = 2 * depth`.

The current change is documentation and the remediation plan.
Approval of the [refactor checklist](REFINEMENT_OF_E8_KERNELS.md#4-e8-prefill-refactor-checklist)
is required before editing C++ kernel files.
