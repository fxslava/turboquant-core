#include "tests/common/turboquant_production.hpp"
#include "src/turboquant/decode/native/vector/routine_vector_online_softmax.hpp"

#include <limits>

using namespace tq_production;
namespace e8 = e8_decode;

namespace {
struct Merge {
    float maximum = -std::numeric_limits<float>::max(), sum = 0, next = 0, alpha = 0, beta = 0;
    std::array<float, kDim> accumulator{};
    const float* partial = nullptr;
    void update_max_and_weights() {
        next = std::max(maximum, partial[kDim]);
        alpha = std::exp(maximum - next);
        beta = std::exp(partial[kDim] - next);
    }
    void update_denominator() { sum = sum * alpha + partial[kDim + 8] * beta; }
    void update_accumulator() {
        for (unsigned c = 0; c < kDim; ++c)
            accumulator[c] = accumulator[c] * alpha + partial[c] * beta;
    }
    void commit_max() { maximum = next; }
};

void coverage() {
    for (const unsigned length : {0u, 1u, 63u, 64u, 65u, 127u, 128u, 129u, 193u, 4097u, 65535u, 65536u, 131071u})
        for (const unsigned block : kBlocks)
            for (const unsigned splits : {1u, 2u, 8u, 32u, 64u, 257u}) {
                std::vector<unsigned> visits(ceil_div(length, 64), 0);
                std::uint64_t rows = 0;
                for (unsigned split = 0; split < splits; ++split) {
                    const auto r = e8::split_range(length, block, splits, split);
                    require(r.first_tile % (block / 64) == 0, "split is not page aligned");
                    require((r.tiles != 0) == (r.last_rows != 0), "empty split tail is not neutral");
                    if (!r.tiles) continue;
                    require(r.last_rows <= 64, "invalid tail");
                    rows += (r.tiles - 1) * 64 + r.last_rows;
                    for (unsigned t = 0; t < r.tiles; ++t)
                        require(++visits.at(r.first_tile + t) == 1, "overlapping split");
                }
                require(rows == length && std::all_of(visits.begin(), visits.end(), [](auto x) { return x == 1; }), "split misses rows");
            }
    require(e8::workspace_floats(16, 1, 1) == 0, "unsplit must not allocate workspace");
    require(e8::partial_offset(1u << 24, 7, 8) > UINT32_MAX, "partial offsets truncate");
    static_assert(e8::kPartialTail == layout::kPartialTail);
    static_assert(e8::kPartialStride == kDim + layout::kPartialTail);
}

void long_context() {
    for (const auto seqs : {4u, 16u})
        for (const auto splits : {1u, 8u, 32u, 64u, 257u}) {
            const Plan plan({"long", seqs, 1048576, 4, 6, splits, true}, 1024);
            const E8Schedule schedule(plan);
            const auto& c = schedule.launch;
            require(!plan.device_limit(Mode::e8, "decode"), "1M context planning rejected");
            require(c.context_tiles == 16384 && c.splits == splits, "1M launch geometry changed");
            require(schedule.tasks.size() == std::uint64_t{seqs} * 4 * splits, "task count truncated");
            auto* pointer = reinterpret_cast<void*>(std::uintptr_t{256});
            const e8::Buffers b{pointer, pointer, pointer, pointer, pointer,
                nullptr, nullptr, nullptr, pointer, splits > 1 ? pointer : nullptr};
            require(e8::valid_launch(c, b), "1M launch rejected");
            for (unsigned seq = 0; seq < seqs; ++seq)
                for (unsigned kv = 0; kv < 4; ++kv) {
                    std::uint64_t rows = 0, next = 0;
                    for (unsigned split = 0; split < splits; ++split) {
                        const auto index = (std::uint64_t{seq} * 4 + kv) * splits + split;
                        const auto& task = schedule.tasks[index];
                        const auto range = e8::split_range(plan.lengths[seq], 1024, splits, split);
                        require(range.first_tile == next, "1M slices skip or overlap strips");
                        next += range.tiles;
                        rows += range.tiles ? (range.tiles - 1) * 64 + range.last_rows : 0;
                        require(task.tiles == range.tiles && task.offsets_index == index * schedule.stride,
                            "1M task metadata truncated");
                        for (std::uint64_t tile = 0; tile < task.tiles; ++tile) {
                            const auto logical = range.first_tile + tile;
                            const auto page = plan.physical(seq, static_cast<unsigned>(logical / 16));
                            // Independent byte-address calculation through the reversed page map.
                            const auto expected = (std::uint64_t{page} * 16 * 4 + (logical % 16) * 4 + kv) * 4352;
                            require(schedule.offsets[task.offsets_index + tile] == expected, "64-bit strip address differs");
                        }
                        // Every cache refill (including a final partial chunk) fits the padded slice.
                        for (std::uint64_t tile = 0; tile < task.tiles; tile += e8::kOffsetCacheTiles) {
                            const auto count = std::min<std::uint64_t>(task.tiles - tile, e8::kOffsetCacheTiles);
                            require(tile + (count + 3) / 4 * 4 <= schedule.stride, "offset refill overruns padded map");
                        }
                    }
                    require(rows == static_cast<unsigned>(plan.lengths[seq]), "1M plan misses tokens");
                }
            if (seqs == 16)
                require(schedule.offsets.front() > UINT32_MAX, "test must exercise HBM addresses above 4GiB");
        }
    const auto wide = e8::split_range((std::uint64_t{1} << 40) + 63, 1024, 1, 0);
    require(wide.tiles > UINT32_MAX && wide.last_rows == 63, "strip count truncated to 32 bits");
    require(e8::partial_offset(1u << 24, 63, 64) > UINT32_MAX, "large split workspace offset truncated");
    require(!e8::valid_workspace(UINT32_MAX, UINT32_MAX, UINT32_MAX), "workspace overflow accepted");
    require(e8::split_range(1024, 192, 1, 0).tiles == 0, "unsupported page geometry accepted");
}

void cli() {
    for (const auto text : {"32768", "32K", "32k"})
        require(parse_integer(text, true) == 32768, "32K context parsing failed");
    require(parse_integer("256K", true) == 262144 && parse_integer("1M", true) == 1048576,
        "long context suffix parsing failed");
    for (const auto text : {"0", "-1", "1G", "1MB", "2147483648", "999999999999999999999999"}) {
        bool rejected = false;
        try { (void)parse_integer(text, true); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "invalid context accepted");
    }
    char program[] = "test", mode[] = "--mode", e8mode[] = "e8", stage[] = "--stage", decode[] = "decode";
    char profile[] = "--profile", name[] = "qwen35-gqa6", context[] = "--context", one_m[] = "1M";
    char block[] = "--block-size", size[] = "1024", split[] = "--split-k", count[] = "128", single[] = "--single-pass";
    char* argv[]{program, mode, e8mode, stage, decode, profile, name, context, one_m, block, size, split, count, single};
    const Filters f(static_cast<int>(std::size(argv)), argv);
    unsigned visits = 0;
    f.visit([&](const Plan& plan, Mode, std::string_view) {
        require(plan.p.context == 1048576 && plan.p.splits == 128 && plan.block == 1024 && f.single_pass,
            "CLI overrides were not applied");
        ++visits;
    });
    require(visits == 1, "CLI did not select a single case");
}

void wave_v11_parity() {
    for (const unsigned length : {0u, 1u, 63u, 64u, 65u, 193u, 1048576u})
        for (const auto block : kBlocks)
            for (const unsigned splits : {1u, 8u, 32u, 257u}) {
                Plan plan({"parity", 1, std::max(1u, length), 1, 6, splits, false}, block);
                plan.lengths[0] = static_cast<std::int32_t>(length);
                const auto request = tiling::decode_tiling_request(plan.native_launch());
                TilingWords words(tiling::decode_tiling_words(request.tokens, request.splits, request.grid));
                require(tiling::build_decode_tiling(request, plan.lengths.data(), plan.table.data(), words.data()) ==
                    tiling::DecodeTilingStatus::kOk, "Wave-v11 native planner rejected parity shape");
                const auto pages = ceil_div(length, block);
                const auto width = ceil_div(pages, splits);
                for (unsigned split = 0; split < splits; ++split) {
                    const auto& native = words.storage[split];
                    const auto e8_range = e8::split_range(length, block, splits, split);
                    // Frozen Wave-v11 formula, kept only in this independent test.
                    const auto first = std::uint64_t{split} * width;
                    if (first >= pages) {
                        require(native.num_tiles == 0 && e8_range.tiles == 0 && e8_range.last_rows == 0,
                            "dead native/E8 split differs from Wave-v11");
                        continue;
                    }
                    const auto end = std::min<std::uint64_t>(pages, first + width);
                    const auto rows = std::min<std::uint64_t>(length, end * block) - first * block;
                    require(native.block_start_idx == first && native.blocks_in_split == end - first,
                        "native page partition differs from Wave-v11");
                    require(native.num_tiles == (rows + 63) / 64 && native.tail_rows == rows % 64,
                        "native ragged tail differs from Wave-v11");
                    require(e8_range.first_tile == first * (block / 64) && e8_range.tiles == native.num_tiles &&
                        e8_range.last_rows == (native.tail_rows ? native.tail_rows : 64),
                        "E8 page/strip/tail conversion differs from native tiling");
                }
            }
    for (const unsigned splits : {1u, 8u, 32u, 257u}) {
        constexpr unsigned token = 3, head = 5, heads = 24;
        const auto flat_head = std::uint64_t{token} * heads + head;
        const auto split = splits - 1;
        require(e8::partial_offset(flat_head, split, splits) ==
            ascend_micro::gemm_reduce::kPartialRowOffset(token, head, split, heads, splits),
            "E8/native partial record layout differs");
        static_assert(e8::kPartialTail == layout::kPartialTail);
        static_assert(ascend_micro::gemm_reduce::kPartialMaxLane == layout::kPartialMaxLane);
        static_assert(ascend_micro::gemm_reduce::kPartialSumLane == layout::kPartialSumLane);
    }
    Plan broken({"unmapped", 1, 65, 1, 1, 1, false}, 1024);
    broken.table[0] = -1;
    bool rejected = false;
    try { (void)E8Schedule(broken); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "E8 planner accepted an unmapped page");
}

void single_pass_reference() {
    const Plan plan({"slice", 1, 193, 1, 1, 8, false}, 128);
    const E8Schedule schedule(plan, true);
    require(e8::workspace_floats(schedule.launch.lanes, schedule.launch.groups,
        schedule.launch.splits, schedule.launch.single_pass) == 0, "slice plan requires workspace");
    for (unsigned split = 0; split < plan.p.splits; ++split) {
        const auto expected = attention_reference(plan, Mode::e8, false, split);
        const auto range = e8::split_range(193, 128, plan.p.splits, split);
        const auto begin = range.first_tile * 64;
        const auto end = range.tiles ? begin + (range.tiles - 1) * 64 + range.last_rows : begin;
        std::array<long double, kDim> numerator{};
        long double denominator = 0;
        for (auto row = begin; row < end; ++row) {
            std::array<float, kDim> key{}, value{};
            reconstruct(Mode::e8, plan.pattern_row(0, static_cast<unsigned>(row)), 0, 0, key.data());
            reconstruct(Mode::e8, plan.pattern_row(0, static_cast<unsigned>(row)), 0, 1, value.data());
            const long double weight = std::exp(static_cast<long double>(key[query_channel(0, 0)]) *
                query_value(0, 0) * kAttentionScale);
            denominator += weight;
            for (unsigned c = 0; c < kDim; ++c) numerator[c] += weight * value[c];
        }
        for (unsigned c = 0; c < kDim; ++c)
            require(std::abs(expected[c] - (denominator ? numerator[c] / denominator : 0)) < 1e-12L,
                "single-pass reference differs from independent slice attention");
    }
}

void numerical(unsigned length, unsigned block, unsigned splits) {
    constexpr unsigned heads = e8::kHeads;
    constexpr float sentinel = 123456.0f;
    std::vector<float> work(2 + std::uint64_t{heads} * splits * e8::kPartialStride, sentinel);
    std::vector<std::array<float, kDim>> values(length);
    std::vector<float> scores(length);
    for (unsigned row = 0; row < length; ++row) {
        reconstruct(Mode::e8, row, 0, 1, values[row].data());
        scores[row] = (int(row % 31) - 15) * 4.0f;
    }
    const auto reference_max = length ? *std::max_element(scores.begin(), scores.end()) : 0;
    std::array<long double, kDim> reference{};
    long double denominator = 0;
    for (unsigned row = 0; row < length; ++row) {
        const long double weight = std::exp(static_cast<long double>(scores[row] - reference_max));
        denominator += weight;
        for (unsigned c = 0; c < kDim; ++c) reference[c] += weight * values[row][c];
    }
    for (unsigned head = 0; head < heads; ++head) {
        for (unsigned split = 0; split < splits; ++split) {
            const auto r = e8::split_range(length, block, splits, split);
            auto* partial = work.data() + 1 + e8::partial_offset(head, split, splits);
            std::fill_n(partial, e8::kPartialStride, 0.0f);
            partial[kDim] = -std::numeric_limits<float>::max();
            const auto begin = r.first_tile * 64;
            const auto end = r.tiles ? begin + (r.tiles - 1) * 64 + r.last_rows : begin;
            for (unsigned row = begin; row < end; ++row) partial[kDim] = std::max(partial[kDim], scores[row]);
            for (unsigned row = begin; row < end; ++row) {
                const float weight = std::exp(scores[row] - partial[kDim]);
                partial[kDim + 8] += weight;
                for (unsigned c = 0; c < kDim; ++c) partial[c] += weight * values[row][c];
            }
        }
        Merge merge;
        for (unsigned split = 0; split < splits; ++split) {
            merge.partial = work.data() + 1 + e8::partial_offset(head, split, splits);
            ascend_micro::vector_merge_partials(merge);
        }
        require(merge.maximum == (length ? reference_max : -std::numeric_limits<float>::max()),
            "merged maximum differs from unsplit oracle");
        require(std::abs(merge.sum - denominator) <= 2e-5L * denominator, "wrong shifted denominator");
        if (length)
            require(std::abs(merge.maximum + std::log(merge.sum) -
                (reference_max + std::log(denominator))) < 1e-5L, "wrong log-sum-exp");
        for (unsigned c = 0; c < kDim; ++c) {
            const auto expected = denominator ? reference[c] / denominator : 0;
            const auto actual = merge.accumulator[c] / std::max(1.0f, merge.sum);
            require(std::isfinite(actual) && std::abs(actual - expected) < 2e-5L, "FP32 merge differs from unsplit long-double oracle");
        }
    }
    require(work.front() == sentinel && work.back() == sentinel, "workspace guard modified");
}

void profiles() {
    for (const auto& p : kProfiles) {
        if (std::string_view(p.name) != "split8" && std::string_view(p.name) != "deepseek-v4-flash-64k" && std::string_view(p.name) != "qwen35-gqa6") continue;
        auto selected = p;
        selected.splits = 8;
        for (const auto block : kBlocks)
            require(!Plan(selected, block).device_limit(Mode::e8, "decode"), "requested Split-K profile rejected");
    }
    auto* pointer = reinterpret_cast<void*>(std::uintptr_t{256});
    e8::Buffers b{pointer, pointer, pointer, pointer, pointer, nullptr, nullptr, nullptr};
    e8::Launch c;
    require(e8::valid_launch(c, b), "legacy launch rejected");
    c.lanes = e8::kMaxGrid + 1;
    b.tasks = pointer;
    c.context_tiles = c.tiles;
    require(e8::valid_launch(c, b), "grid-stride launch rejected");
    require(e8::launch_grid(e8::task_count(c)) == e8::kMaxGrid, "physical grid exceeds launch limit");
    c.lanes = 1;
    c.splits = 8;
    require(!e8::valid_launch(c, b), "missing split workspace accepted");
    b.tasks = b.workspace = pointer;
    c.context_tiles = 64;
    require(e8::valid_launch(c, b), "batched launch rejected");
    c.splits = 9;
    require(e8::valid_launch(c, b), "split nine rejected");
    c.splits = 128;
    require(e8::valid_launch(c, b), "split 128 rejected");
    b.workspace = nullptr;
    c.single_pass = true;
    require(e8::valid_launch(c, b), "single-pass needs a workspace");
    require(e8::workspace_floats(16, 2, 128, true) == 0, "single-pass allocates a workspace");
    c.single_pass = false;
    c.splits = 1;
    c.attention_scale = std::numeric_limits<float>::quiet_NaN();
    require(!e8::valid_launch(c, b), "NaN scale accepted");
}
}

int main() try {
    coverage();
    profiles();
    long_context();
    cli();
    single_pass_reference();
    wave_v11_parity();
    for (const unsigned length : {0u, 1u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 129u, 193u, 1025u})
        for (const auto block : kBlocks)
            for (const unsigned split : {1u, 2u, 8u, 32u, 64u}) numerical(length, block, split);
    std::puts("E8 Split-K page coverage, FP32 merge, empty/odd tails, guards and launch validation PASS");
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
