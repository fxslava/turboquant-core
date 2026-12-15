# Batched sealed E8 decode and NPU measurements

The packet ABI and label/dequantization arithmetic remain sealed. The reader
accepts any positive 32-bit `split_k` that fits available memory, divides
context on 64/128/256/512/1024-token page boundaries, and handles empty,
single-tile and odd-tile slices. A refillable 256-entry UB offset cache streams
arbitrary numbers of 64-token strips; it does not limit slice length.
Strip counters, task indices and GM byte offsets use 64-bit arithmetic.
`--split-k` and `--context` override the selected profile's defaults; context
accepts integers or binary K/M suffixes (32K, 256K, 1M).

One MIX reader launch has `Block Dim = batch * kv_heads * split_k` logical
blocks. The reader queries hardware and active quotas to cap physical grids,
which stride over logical tasks when
needed. Each block handles its query groups of six heads internally. For
`qwen35-gqa6` and `split8` at eight splits, there are 128 logical reader tasks.
Physical grids are at most 28 or 32 on the corresponding hardware profiles.
`deepseek-v4-flash-64k` has 32 logical tasks, with two query groups per block. Logical
block count is not a measurement of physical core utilization.

With one split or `--single-pass`, output is written directly and no workspace is allocated or
accessed. With multiple splits in normal mode, each padded head writes 256 FP32 accumulated
values, an eight-lane max block and an eight-lane sum block. A separate AIV
kernel uses LM4's `NativeMergeEngine` / `vector_merge_partials` routine, then
normalizes and rounds to BF16. Kernel ordering on the same stream publishes
the partials before reduction. Workspace bytes are
`lanes * query_groups * 6 * split_k * 272 * sizeof(float)`.
The vector merge streams one partial at a time, so its UB allocation is
independent of split count. Single-pass mode normalizes each split locally
into its own BF16 slice and skips the reducer; only split-k 1 produces complete
attention in this mode. See the [long-context handoff matrix](../benchmarks/README.md#long-context-e8-handoff-on-ascend950pr_9599)
for exact event-timed comparisons and packet compression accounting.

## Optional FP32 softmax statistics

`launch_e8_fused_decode_stats(stream, launch, buffers, stats)` accepts a
32-byte aligned buffer with one 64-byte record per physical BF16 output
head. Allocate `head_count(*launch) * (launch->single_pass ? launch->splits : 1)`
records. Normal mode orders them by lane, group, then head within the group.
Single-pass mode inserts the split dimension immediately before the head
within the group. Each record holds the scaled maximum at FP32 index 0 and
the sum of exponentials shifted by that maximum at index 8. Ignore all
other lanes. A normal multi-split launch exports the merged state once.

`launch_e8_serving_decode_stats(stream, launch, buffers, stats)` gathers just
these two values into contiguous FP32 `[tokens, heads, 2]` in logical query
order. Allocate `stats_scratch_bytes(scratch_layout(*launch))` bytes of
scratch. The extra space is 64 bytes per padded output head, independent
of split count. Use separate aligned allocations for scratch, output and
statistics. The C interfaces take raw pointers and cannot check their sizes.
Keep allocations live until the stream completes. A null statistics pointer
uses the original scratch size and skips the additional transfers.

For a nonempty prefix, `logZ = maximum + log(sum)`. An empty prefix has
zero output, maximum `-FLT_MAX`, zero sum and logZ of negative infinity.
For a nonempty exact window, the prefix weight is
`sigmoid(prefix_logZ - window_logZ)`. Merge the contexts in a common basis.
Handle two empty inputs explicitly to avoid subtracting two infinities.

## Standalone serving packet path

`e8_serving.hpp` adds a live packet scatter and a decode adapter around the sealed
reader. Scatter accepts already encoded UINT16 labels `[2, tokens, kv_heads, 32]`,
FP32 scales `[2, tokens, kv_heads]`, and INT64 slots. Live slots must be unique
and in cache range; negative slots preserve the
cache; other rows keep the 4,352-byte packet ABI, including scales at byte 4,096.
The vLLM integration rotates and encodes BF16 activations on device using the
existing PyTorch codebook search before this native scatter. This is a
correctness-first path with substantial encoder search cost.

The adapter consumes normalized rotated FP32 queries `[batch, heads, 256]`,
device INT32 block tables and context lengths. It prepares padded queries,
tasks and packet offsets on device, invokes the reader and optional split
reducer, then gathers BF16 output in cache basis. The caller applies inverse
rotation. `scratch_layout` sizes task records, padded offset maps, queries,
output and split workspace together. Capture replays device metadata preparation
without CPU tensor reads. Zero-length capture rows become empty reader tasks.

The serving path queries effective hardware capacity, bounds each physical
launch by that count, and permits split counts up to
`max(1, floor(aic_core_count / (batch * kv_heads)))`. On 28 AICs,
`batch=1, kv_heads=4` permits seven splits and `batch=4, kv_heads=4` permits one.
Unsplit padded batches stride over tasks with a capped physical grid. The E8
reader uses stream ordering and paired pipeline handshakes rather than
`SyncAll`; empty tasks still traverse the reader's drain path.

Build the short runner in the CANN 9.2.1 image:

```bash
export TQ_BUILD_ROOT="$HOME/tq-e8-standalone"
bash scripts/wsl_docker.sh cmake -S /workspace/turboquant-core -B sim \
  -DRUN_MODE=sim -DSOC_VERSION=Ascend950PR_9599 \
  -DTQ_BUILD_KERNELS=ON -DTQ_BUILD_E8_KERNELS=ON
bash scripts/wsl_docker.sh cmake --build sim --target test_e8_serving_sim -j4
```

After independent source/ISA review, run each model topology serially under
the shared simulation phase guard. Each case enforces at most four live tiles
per sequence and a 180-second watchdog:

```bash
bash scripts/wsl_docker.sh --model-cores 28 bash \
  /workspace/turboquant-core/scripts/check_e8_serving_short.sh \
  /workspace/build/sim/bin/test_e8_serving_sim 28 /workspace/build/short-28
bash scripts/wsl_docker.sh --model-cores 32 bash \
  /workspace/turboquant-core/scripts/check_e8_serving_short.sh \
  /workspace/build/sim/bin/test_e8_serving_sim 32 /workspace/build/short-32
```

The optional runner mode `stats` checks the exported statistics and an
exact-window merge. For serial simulation, `compact` and `compact-stats`
use one KV head and five query heads with the same packet and output checks.

The runner checks exact scattered label and scale bytes, untouched packet rows,
allocation canaries, output against the frozen unsplit E8 golden and stream
drain. A batch-eight, five-head GQA case covers more logical workers than
physical cores and head padding. Its optional final argument `graph` adds two
native replays, changing scales, context lengths and valid page mappings in the
same allocations before the second replay. `invalid` and `invalid-graph` also
check that negative and out-of-range live page tables produce neutral output.
A malformed live page neutralizes its entire split partition; remaining valid
partitions still contribute, with no fallback read from packet zero.
Replay validation covers changed contents at fixed captured addresses. It does
not rebind a graph to newly allocated tensor storage. Keep effective Cube/Vector
quotas fixed throughout a captured graph's lifetime; rebuild metadata/scratch
and recapture after quota changes. Native submission queries current stream
and thread resource limits afresh and fails closed if they differ from the
planned capacity.
The fixture starts from encoded packets; raw activation encoder parity is a
separate Python check. CPU oracle success, compilation, CAModel execution and
physical graph replay are separate validation results.

For physical Ascend950PR_9599 validation, source CANN's environment and run:

```bash
cmake -S . -B build-e8-npu -DRUN_MODE=npu -DSOC_VERSION=Ascend950PR_9599 \
  -DTQ_BUILD_KERNELS=ON -DTQ_BUILD_E8_KERNELS=ON
cmake --build build-e8-npu --target test_e8_serving_npu -j4
./build-e8-npu/bin/test_e8_serving_npu 1 193 4 28 graph
./build-e8-npu/bin/test_e8_serving_npu 4 65 1 28 graph
./build-e8-npu/bin/test_e8_serving_npu 4 0 1 28 graph
./build-e8-npu/bin/test_e8_serving_npu 8 1 1 28
./build-e8-npu/bin/test_e8_serving_npu 1 193 4 28 invalid-graph
```

## Wave-v11 planner alignment

The canonical page/strip calculation is `decode_page_slice` in
`turboquant_tiling.h`, shared by the native tiling builder and E8's adapter.
It uses the ceil-width page partition from Wave-v11
`b3d60583514687fdc70683255bf6489c0b364aa4`, through the widened
`turboquant_splitk::Partition` helper. This replaces the earlier E8
floor-balanced partition in `fe91ba525dedd31df4399ebae87cdc7e0b0cdd60`.
The host gate compares both codecs' descriptors with the frozen Wave-v11
formula, including full, ragged and empty slices. Native descriptor size,
field offsets and fused-short-context behavior are preserved.

E8's partial-record offset delegates to `gemm_reduce::kPartialRowOffset`;
its 272-float stride and max/sum lane positions match the existing native
layout and the statistics-preservation fix in
`3a64beabe9a6ae11de05c078a236301a737ef0f3`. No Cube reducer split limit
is applied to E8's streaming vector merge. The E8 launch/task metadata widened
to 64-bit counters must be rebuilt together with its host glue and runners;
the sealed packet ABI and native LM4 descriptor ABI remain unchanged.

## Local WSL gates

Use the image and environment wrapper in [BUILD.md](BUILD.md). These gates
need no physical NPU:

```bash
bash scripts/wsl_docker.sh cmake -S /workspace/turboquant-core -B build-host \
  -DTQ_BUILD_KERNELS=OFF -DTQ_BUILD_E8_KERNELS=OFF
bash scripts/wsl_docker.sh cmake --build build-host --target tq_host_tests tq_generate_goldens -j4
bash scripts/wsl_docker.sh ctest --test-dir build-host -L host --output-on-failure

bash scripts/wsl_docker.sh cmake -S /workspace/turboquant-core -B build-sim \
  -DRUN_MODE=sim -DSOC_VERSION=Ascend950PR_9599 \
  -DTQ_BUILD_KERNELS=ON -DTQ_BUILD_E8_KERNELS=ON
bash scripts/wsl_docker.sh cmake --build build-sim --target tq_sim_tests tq_benchmarks -j4
bash scripts/wsl_docker.sh ./build-sim/bin/test_turboquant_production_sim \
  --list --mode e8 --stage decode --split-k 8
```

The 11 CPU CTests include a new E8 test for page coverage, 64-bit addressing,
empty workers, FP32 workspace merges against an independent unsplit
long-double oracle, guards and launch validation. Build/catalog checks do
not execute CAModel kernels or establish device numerical accuracy.
Simulator timing runs are rejected; the accuracy runner remains available
for separately admitted bounded model workloads.

## Physical-server accuracy and timing

Run inside `quay.io/ascend/vllm-ascend:v0.30.0-a5` on an Ascend950PR server with its driver
and the current source checkout. These commands are a server handoff;
no SSH connection or physical execution is required for local development.
Rebuild the reader and runners together; the expanded launch descriptor is
not binary-compatible with archived executables built against the old header.

```bash
cd /workspace/turboquant-core
unset ASCEND_TOOLKIT_LATEST_HOME TOOLCHAIN_HOME CMAKE_PREFIX_PATH SOC_VERSION
source /usr/local/Ascend/cann-9.2.1/set_env.sh
cmake -S . -B build-npu -DRUN_MODE=npu -DSOC_VERSION=Ascend950PR_9599 \
  -DTQ_BUILD_KERNELS=ON -DTQ_BUILD_E8_KERNELS=ON
cmake --build build-npu --target tq_npu_tests tq_benchmarks -j4

./build-npu/bin/test_turboquant_production_npu --device 0 --mode e8 --stage decode \
  --profile qwen35-gqa6 --split-k 8 --block-size 128
# Exercise odd split lengths and the one-split direct-output path as well.
for splits in 1 3 5 8; do
  ./build-npu/bin/test_turboquant_production_npu --device 0 --mode e8 --stage decode \
    --profile qwen35-gqa6 --split-k "$splits" --block-size 64
done
./build-npu/bin/bench_turboquant_production_npu --device 0 --mode e8 --stage decode \
  --profile qwen35-gqa6 --split-k 8 --block-size 128 \
  --warmup 20 --iterations 100 --timing graph --samples

# Accuracy, unprofiled device timing, then hardware profiling for all three
# requested profiles at both block sizes. Select a fresh output directory.
bash scripts/profile_e8_decode.sh 0 build-npu results/e8-splitk-run1
```

The script stops on accuracy, collection, export or parsing failures. Its
`measurement.json` includes every ACL-event sample from both unprofiled and
profiled runs and the exported reader/reducer rows with `Task Duration(us)`,
`Block Dim`, `Mix Block Dim`, `aiv_vec_ratio` and `aic_mte2_ratio`. Missing
per-task counters remain null; missing entire required metric groups cause
an error. Raw logs and CSV paths/row numbers are retained.

To compare qwen at one and eight splits, repeat the accuracy and timing
commands with `--split-k 1` and `--split-k 8`, keeping all other arguments
fixed. Unsplit 64K and 1M contexts use the same bounded offset cache and
stream without a per-slice strip ceiling.

## What the measurements mean

`--timing graph` is the native default. Warmup and initialization happen
before capture. At least one untimed initialization launch occurs even
with `--warmup 0`. The entire sample sequence is captured as
`event-start → reader → optional reduction → event-stop`, then submitted
with one `aclmdlRIExecuteAsync`. External timestamp events remain observable
after replay. `aclrtEventElapsedTime` supplies all samples; no host clock or
host synchronization interval supplies the reported device latency.
Capture or timing errors fail the benchmark without a wall-clock fallback.
Verification witness writes are disabled in timing mode.
Output fields are `device_p50_us`, `device_p95_us`, `device_mean_us` and
`device_effective_GB_s`; bandwidth uses the device median. E8 accuracy runs
fail when cosine is below 0.99999 or a GM guard changes.
Vector accumulator dependencies retain explicit V-pipe fences when the
witness-copy synchronization is skipped.

The event span includes device scheduling, event boundaries and the gap
between reader and reduction. It is labelled `captured_device_stream`, not
claimed as an instruction-only duration. `--timing events` provides an
explicit eager comparison labelled `eager_device_stream`, where CPU
submission gaps can appear. `msprof` task durations provide the separate
kernel execution view. Profiler instrumentation can change timing; keep
profiled and unprofiled results separate. CSV rows may include warmup tasks
and are not paired to event samples by index.

Pipe ratios are per-core cycle fractions, not additive percentages of
event latency. Block Dim describes launch geometry, not measured active
core occupancy. No speedup or utilization claim is established by a build,
catalog listing, or synthetic parser test.

API references: [ACL stream capture](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1782.html),
[external event recording](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_2187.html),
[device event timestamps](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/others/acldevg/runtime_doc_dev_0023.html),
[logical block dimensions](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_10_00021.html),
and [hardware pipe metrics](https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_performance_data.md).
