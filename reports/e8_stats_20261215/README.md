# E8 FP32 softmax statistics review · 15 December 2026

**Scope.** Core base `50cf4e6712e6c75040ab56c955e5e5e1374f0f6b`, plugin `codex/swa-sink` at [cec18706](https://github.com/fxslava/vllm-ascend/commit/cec18706f6a00b858b7a6311ed61fd394e541bca). Local source and simulation review. Physical NPU qualification remains open.

## Port and corrections

The four shared C++ files matched the plugin commit's parent after line-ending normalization. The two host stubs differed in relative include paths. Kept the core includes and imported only the native changes. The [ABI guide](../../docs/E8_SPLITK.md) gives allocation and lifetime requirements.

* Added optional statistics entry points in `common/e8_decode.hpp` and `common/e8_serving.hpp`. The old C entry points forward null. Launch and buffer structs, output shape, split capacity and original scratch size are unchanged. The internal fused reader, reducer and gather now take 11, 3 and 4 GM pointers respectively. Rebuild both device libraries and stubs together.
* Updated both `src/host/asc_e8_*.cpp` launch stubs for reader and serving. No torch, plugin metadata or attention backend entered core. The existing plugin binding validates aligned disjoint contiguous FP32 pairs, device, shape and extended scratch. The Python allocation uses 64 bytes per padded head in addition to the maximum regular workspace. No additional binding or sizing correction was needed.
* **Raw single-pass race.** The incoming change addressed BF16 by job and split, but statistics by job alone. Parallel splits could overwrite one record and leave another untouched. Both now use `output_job = single_pass ? job * splits + split : job`. Ordinary Split-K still indexes partials by unsplit head and split. Serving never requests diagnostic single-pass. The initial port already included this fix. The racy version was not executed.
* **Gather overhead.** The incoming channel-zero branch serialized two pairs of SIMT accesses and retained repeated 64-bit token/head divisions. One block already has exactly 256 channels. Now it strides over flattened logical heads, selecting the KV lane by division by the GQA ratio. The physical index is `lane * groups * 6 + logical % ratio`. The first two channels each transfer one FP32. The 64-bit loop prevents wraparound, and validated `tokens * heads <= UINT32_MAX` bounds the narrower quotient. Addresses stay 64-bit. This also covers groups beyond six heads.
* Backported both corrections to the two plugin kernel files. Moved the header comment into core documentation to satisfy the shared source check. Updated only the four shared and five plugin binding digests in both SOURCE_SYNC inventories. Plugin `scripts/check_turboquant_sync.py --core ...` passed byte-for-byte.

## Pipeline and memory audit

1. Prepare and scatter issue cache-global stores and thread fences. The reader invalidates the entire data cache and issues the DDR barrier. Prepare, MIX reader, optional AIV reduction and gather execute in stream order. Gather uses the existing entire-cache invalidation and cache-global loads. Separate streams require distinct scratch/output or caller ordering.
2. The two AIV owners stage 32 rows each. MTE2→V protects packet loads, V→MTE3 protects L1 publication and MTE3→S drains it. Offset refill uses S→MTE2→S. Ring tags 0/1 publish input, 2/3 release reusable slots, 4 publishes QK, 5 returns probabilities and 6 publishes PV. Cube orders MTE1→M→FIX→S. Tags 7/8 close nonempty work. Empty tasks skip both sides of those handshakes. Cross-core tags are separate from HardEvent ID 0, paired inside Sync. No new event, barrier or task was added.
3. The unmodified 158,464-byte reader UB holds separate maximum and sum regions of 96 live bytes each plus padding. Softmax stores eight FP32 lanes per local head. Normalize reads the sum and changes only the accumulator. After BF16 cast, V→MTE3 covers all three sources. Each AIV writes its 1,536-byte output plus six separate 32-byte blocks when enabled. The last head ends exactly at the record boundary. Both owners drain MTE3→S before reusing UB or returning credit 8. No added MTE2 consumer or intervening writer exists.
4. Ordinary split tasks only write 272-float partials. Each head owns one contiguous set of splits. In 4,096-byte reducer UB, float ranges [0,256), [256,528), [528,568), [576,704) and [704,832) hold accumulator, partial, state, broadcasts and equivalent BF16 result storage. V→MTE2 and MTE2→V bracket partial reuse. The merged maximum and denominator are state[0] and state[8]. One 64-byte export reads [528,544) after V→MTE3 and before the existing MTE3→S. Only the two designated lanes are meaningful. A zero denominator is preserved during normalization.
5. The optional region starts at aligned layout.bytes after all partials. With P = tokens × KV heads × groups × 6, physical record h occupies [64h,64h+64) relative to this base. Logical output uses exactly 8 × tokens × heads bytes. Gather skips the padding. All observed UB→GM addresses and lengths were 32-byte aligned and the serving transfers disjoint. The compact SIMT output uses individual aligned FP32 accesses. The raw pointer APIs rely on caller-provided capacity, alignment and non-aliasing.
6. [Analyzer comparison](analyzer.json) used ascend950pr, all functions, Z3, 5,000 ms and 20,000 ops. Serving was clean. Reader diagnostics matched baseline by severity, rule and message, including **39 fatal, 11 warning, 3 info**. This is not a clean analyzer pass. AKA1004 rejects existing explicit tensor positions, treats register intrinsics as UB tensor APIs and misidentifies local output fields as GM. The code binds distinct UB and GM tensors and traces show UB→OUT. AKA2010 misses the templated M_FIX handshake visible in the Cube trace. Other limitations include unresolved layouts, event templates and SIMT/SIMD sharing. No new diagnostic was introduced. These inspections and the executed paths support retaining existing synchronization. They cannot prove all hardware schedules.

### Pre-commit classification of the 39 fatal reports

All are inherited AKA1004 diagnostics in the reader translation unit. Line numbers refer to the reviewed core file. The classification comes from following operand types and address spaces in the source and comparing the recorded traces.

|Count|Location|Disposition|
|---:|---|---|
|21|130–141, 170–171|False positives. Register arithmetic uses RegTensor operands. The checker applies UB tensor requirements to register overloads.|
|8|177–180|False positives. Four macro expansions each load from and store to the UB accumulator pointer. The checker identifies the local register named acc as both memory operands.|
|2|540, 554|False positives. The reducer's acc is a LocalTensor bound by Ub at line 530. The checker reports the register in another function.|
|3|275, 453, 457|False positives. The offsets and output members are UB tensors bound at lines 217 and 216. The operations are GM→UB, a local cast and UB→GM respectively.|
|5|21, 25, 340|Open SDK compatibility checks. A1, VECCALC, A2, B2 and CO1 correspond to explicit L1, UB and Cube storage in this kernel. The analyzer rejects those positions on its 950PR profile. Validate the SDK and target lowering on the deployment system before clearing these diagnostics.|

The 34 false positives do not waive the five open checks. No new memory-domain fault was identified. Full-grid synchronization, cache visibility and physical graph execution remain separate hardware risks.

## Matched CAModel results

CANN 9.2.1, dav_3510 serial, Ascend950PR_9599 build, isolated two-AIC/four-AIV topology and matching quotas. Batch 1, one KV head, five logical heads, one padded head, 256 channels, 64-row pages. Identical fixtures and compiler settings per comparison. Each row is one execution. The baseline uses original device libraries with the compact test fixture. Initial uses the imported gather with corrected split ownership. Final off/on share the same executable. [Trace data and executable hashes](measurements.json) come from [measure.py](measure.py). Spans use latest done minus earliest start over overlapping blocks. Total ticks include scatter, preparation, inter-kernel gaps and model startup/drain.

|History / splits|Build|Reader|Reducer|Gather|Total ticks|UB→GM bytes|
|---|---|---:|---:|---:|---:|---:|
|3 / 1|Baseline|20,010|—|10,309|64,732|3,072|
|3 / 1|Initial on|20,077|—|14,762|68,898|3,456|
|3 / 1|Final off|20,166|—|9,489|63,569|3,072|
|3 / 1|Final on|20,216|—|10,234|64,578|3,456|
|65 / 2|Baseline|38,839|9,906|7,675|110,549|16,128|
|65 / 2|Initial on|38,563|9,841|10,063|113,389|16,512|
|65 / 2|Final off|38,560|9,730|6,424|107,634|16,128|
|65 / 2|Final on|38,560|9,818|6,682|107,902|16,512|

Final on versus off added 1,009 and 268 total ticks. The disabled single reader was 156 ticks slower than baseline, while overall totals were lower. Differences in unrelated scatter and prepare spans preclude a speedup claim. Added MTE3 traffic was 12 × 32 or 6 × 64 bytes. Gather additionally requests 40 bytes of reads and 40 bytes of writes for five logical pairs. Actual bus/cache-line traffic is unmeasured. No additional score, K/V witness, history tensor or QK work. MMAD counts remained 2 and 4. HardEvent sets/waits remained 50/50 and 126/126 with 9/9 and 18/18 cross-core operations. The longest V→MTE3 wait through MTE3→S completion was 545/560/587 ticks for baseline/off/on at length 3 and 612/610/610 at length 65. The scalar drain retired one tick after the final UB→GM store in the observed groups. These intervals include transfers and queueing. They do not isolate stall cycles.

## Numerical checks

The runner uses frozen label reconstruction, FP32 query scale 1/16, an independent double unshifted softmax, and 0xff inactive packet bytes including NaN scales. Output gates are cosine ≥ 0.99999 and relative L2 < 0.003. The stats gate checks maximum absolute error < 1e-5, relative denominator and absolute LSE errors < 2e-5. The mixed check appends two exact rows with logits ±1 and values ±0.5 and compares to a single combined normalization, with absolute tolerance 0.003. It uses downloaded BF16 context and FP32 statistics. No output statistics existed in the baseline.

|History / splits|Relative L2|Cosine|Max error|Denominator relative error|LSE absolute error|Mixed max absolute error|
|---|---:|---:|---:|---:|---:|---:|
|3 / 1 and 3 / 2|0.0015410492|0.999998814|0|4.63e-8|4.63e-8|0.000236719|
|65 / 2|0.0016096905|0.999998714|0|8.12e-8|8.12e-8|0.000917374|
|0 / 2|0|1|0|0 absolute|−∞ by zero mass|0|

Baseline, initial and both final modes agreed on the matched BF16 metrics, with zero ULP versus rounded golden. The empty case preserved −FLT_MAX and zero denominator. No finite LSE error is defined there. Length 3 with split 2 exercises a live and an empty split. Length 65 exercises reversed pages and a one-row final packet. Packet labels, scales, unused bytes, scratch and output guards, stats padding and stream drain passed on the completed fixtures.

The 65-token single-split run also returned the same rounded golden result and error metrics as two splits (122,378 total, 50,956 reader ticks). Both produced the same recorded maximum, denominator and LSE error bounds. The two-tile instruction completion dump has 15 cross-core signals and only 13 wait records. Both missing first tag-4 waits appear in the popped instruction logs, one per AIV. Thus 15/15 were issued. This is a trace-coverage limitation. The generated V→S ID 7 pairs occur in both baseline and candidate. Source HardEvents use ID 0 and do not claim the compiler's ID 7.

### Standalone and integration checks

* [Direct raw runner](raw.cpp) uses one poisoned packet, three live rows and six heads with no task table or witnesses. Legacy reader kernel span was 19,070 before and 18,986 after. Both had relative L2 0.0015403441, cosine 0.999998814 and zero BF16 ULP. The final executable then launched two single-pass slices using explicit descriptors. The live slice matched the raw output byte for byte, the empty slice was zero, and all 12 stats records passed independent checks with intact guards. Its 39,482 total includes both launches and cannot be compared to 19,758 for the baseline process.
* All five core E8 CTests passed, including exhaustive 65,536-label decoder parity, UB layout, neutral outputs, scratch/geometry contracts, long-context scheduling and the extended long-double Split-K oracle. The numerical matrix covers 12 lengths, five page sizes and five split counts. The short-runner and profile parser suites passed 10 and 4 tests.
* [Serial host replay](host_replay.py) compiled the actual Prepare and Gather functions with host load/store substitutes under ASan/UBSan. All 4,680 cases passed for lengths 0…129, complementary ragged pairs, discontinuous pages, GQA ratios 1/5/6/7/12/13 and splits 1/2/4, with and without stats. This tests indexing and sizes. It cannot simulate concurrent execution.
* Plugin serving contract, host and device syntax checks on both stubs, and CPU/Meta binding checks passed. The binding harness compiled five translation units with PyTorch 2.10.0+cpu and tested schemas, scratch rejection, FakeTensor, symbolic shapes and quotas with device traps. It launched no hardware kernels. The image needed USER and LOGNAME set for an unmapped container UID. CPU attention tests initially mistook a truthy mocked capture status for live graph capture. The two E8 test modules now explicitly request eager execution during reference forward and warmup. Existing capture checks still switch to true. Production capture logic is unchanged.

The final plugin CPU suite passed **88 tests** with four CUDA-only skips and 14 warnings. It covered test_turboquant_precision, test_turboquant_digital_twin, test_turboquant_e8 and test_turboquant_e8_standalone under tests/ut/attention. The digital twin substitutes reference operations for device calls. [Host evidence](host.json) records the binding summary and pytest results.

### Reproduction

Use the original checkout and WSL build artifacts in `/home/dmin/work/e8_stats_1215`. The two-AIC topology is a deliberately small functional model. It does not model production occupancy. The test image was `quay.io/ascend/vllm-ascend:v0.30.0-a5` (local ID 4f78ac408902). For a fresh build choose a new build output directory, keeping the source checkout unchanged. Use the repository's serial simulation lock and phase guard. From the repository root with TQ_BUILD_ROOT set to the build output path, the following commands show the build and inner model invocations. Run each model in a fresh output directory to avoid mixing logs.

```bash
bash scripts/wsl_docker.sh cmake -S /workspace/turboquant-core -B final \
  -DRUN_MODE=sim -DSOC_VERSION=Ascend950PR_9599 -DTQ_BUILD_KERNELS=ON -DTQ_BUILD_E8_KERNELS=ON
bash scripts/wsl_docker.sh cmake --build final --target test_e8_serving_sim -j4
bash scripts/wsl_docker.sh --model-cores 2 bash -c \
  'mkdir replay65 && cd replay65 && timeout -k 5 600 ../final/bin/test_e8_serving_sim 1 65 2 2 compact-stats'
python3 reports/e8_stats_20261215/host_replay.py
python3 reports/e8_stats_20261215/measure.py "$TQ_BUILD_ROOT"
```

Use compact for legacy serving. Other length/split pairs were 3/1, 3/2, 0/2 and 65/1. The original build folder is base, the intermediate is candidate. [Raw build](build_raw.sh) reuses the CMake link flags from base and final in the image. Run each bin/raw with the same model topology. Large instruction dumps stay in the local build output. The compact JSON records retain numerical lines, binary hashes and timing data.

## Physical NPU acceptance plan

1. Rebuild both libraries and the plugin for real dav-3510 hardware. Record device, SDK, firmware, physical capacity and quotas. Verify aligned disjoint buffers, exact sizes, guards and rejection of short scratch. Use the original release as a control.
2. Run raw, serving off/on and the mixed precision backend at actual capacity with batch 1, ragged 4 and a grid-striding padded batch. Test GQA 5/6/8/13, lengths 0/1/31/32/33/63/64/65/129/193 and a long history crossing the offset refill. Use shuffled physical pages, poisoned inactive rows and 1, 2 and maximum legal splits where supported. Include the direct two-slice ownership test.
3. Compare output, maximum, shifted sum, LSE and the rotated prefix plus exact window against independently reconstructed single-softmax results. Enforce the gates above on the bounded fixtures. Check exact neutral outputs, padding and allocation canaries after stream synchronization. Exercise graph replay with changing lengths and page maps, repeated scratch reuse on one stream and isolated concurrent streams with watchdogs.
4. After warmup, alternate baseline, off and on for at least 100 iterations per representative shape. Record event p50/p95, profiler DMA bytes, stalls, clock and grid. Investigate any reproducible disabled regression or anomalous waits before release. Validate end-to-end NPU FIA, rotation and production cache integration. None of the simulation or host evidence establishes physical ordering, graph safety, full-grid liveness or hardware latency.

### Physical rebuild and smoke commands

The pre-commit CANN 9.2.1 build with RUN_MODE=npu compiled and linked the reader, serving library and test_e8_serving_npu in the local image. No device was attached. The full plugin test run stopped during end-to-end collection because libascend_hal.so was unavailable. The focused CPU suite above runs independently of that driver.

Use Linux with a matching Ascend950PR_9599 driver, CANN 9.2.1, torch_npu and vLLM installed. These paths assume both checked-out repositories are under /workspace. The sample requests a 28-AIC quota. Run on a device with at least that capacity.

```bash
set -e
source /usr/local/Ascend/cann-9.2.1/set_env.sh
cd /workspace/turboquant-core
cmake -S . -B build-e8-npu -DRUN_MODE=npu -DSOC_VERSION=Ascend950PR_9599 \
  -DASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.1 \
  -DTQ_BUILD_KERNELS=ON -DTQ_BUILD_E8_KERNELS=ON
cmake --build build-e8-npu --clean-first --target test_e8_serving_npu -j4
./build-e8-npu/bin/test_e8_serving_npu 1 65 2 28
./build-e8-npu/bin/test_e8_serving_npu 1 65 1 28 stats
./build-e8-npu/bin/test_e8_serving_npu 1 65 2 28 stats
./build-e8-npu/bin/test_e8_serving_npu 1 0 2 28 stats
./build-e8-npu/bin/test_e8_serving_npu 8 1 1 28 stats
cd /workspace/vllm-ascend
python3 scripts/check_turboquant_sync.py --core /workspace/turboquant-core
SOC_VERSION=ascend950pr_9599 COMPILE_CUSTOM_KERNELS=1 MAX_JOBS=4 \
  python3 -m pip install -e . --no-build-isolation
python3 -m pytest -p tests.force_npu -sv tests/ut/attention/test_swa_sink_prefill_npu.py -k precision
```
