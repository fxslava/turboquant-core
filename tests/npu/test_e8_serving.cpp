#include "src/turboquant/common/e8_serving.hpp"
#include "tests/common/camodel_session.hpp"
#include "tests/common/captured_stream_scope.hpp"
#include "tests/common/e8_neutral_output.hpp"
#include "tests/common/turboquant_production.hpp"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <limits>
#include <cstring>
#include <string>
#include <vector>

namespace {
using namespace tq_production;
constexpr unsigned kGroup = 6, kMaximumContext = 256;
constexpr std::uint8_t kUntouched = 0xff;

std::size_t aligned(std::size_t bytes)
{
    return static_cast<std::size_t>(e8_serving::align_bytes(std::max<std::size_t>(bytes, 1)));
}

template<class T>
void upload(camodel::GuardedDeviceBuffer& buffer, const std::vector<T>& values)
{
    require(values.size() * sizeof(T) <= buffer.payload_bytes, "upload exceeds guarded allocation");
    std::memcpy(buffer.host_payload(), values.data(), values.size() * sizeof(T));
    buffer.upload();
}

// Independent unshifted double-precision softmax on the frozen packet patterns.
// Append two exact-window rows with logits -1 and +1 and values -0.5 and +0.5.
void check_stats(const Plan& plan, camodel::GuardedDeviceBuffer& stats,
                 const std::vector<std::uint16_t>& actual, const std::vector<double>& expected)
{
    double max_error = 0, sum_error = 0, lse_error = 0, mixed_error = 0;
    const auto count = plan.p.sequences * plan.heads();
    std::vector<float> pairs(2 * count);
    std::memcpy(pairs.data(), stats.host_payload(), pairs.size() * sizeof(float));
    for (auto i = pairs.size(); i < stats.payload_bytes / sizeof(float); ++i)
        require(stats.host[camodel::kGuardBytes / 4 + i] == camodel::kCanary, "stats padding modified");
    for (unsigned index = 0; index < count; ++index) {
        const auto seq = index / plan.heads(), head = index % plan.heads();
        double maximum = -std::numeric_limits<float>::max(), mass = 0;
        for (int row = 0; row < plan.lengths[seq]; ++row) {
            std::array<float, kDim> key;
            reconstruct(Mode::e8, plan.pattern_row(seq, row), head / plan.p.group, 0, key.data());
            const double score = double(key[query_channel(seq, head)]) * query_value(seq, head) * kAttentionScale;
            maximum = std::max(maximum, score);
            mass += std::exp(score);
        }
        const double m = pairs[2 * index], d = pairs[2 * index + 1];
        require(std::isfinite(m) && std::isfinite(d) && (mass ? d > 0 : d == 0), "invalid stats");
        max_error = std::max(max_error, std::abs(m - maximum));
        if (mass) {
            sum_error = std::max(sum_error, std::abs(d / (mass * std::exp(-maximum)) - 1));
            lse_error = std::max(lse_error, std::abs(m + std::log(d) - std::log(mass)));
        }
        const double prefix = d * std::exp(m);
        const double window = std::exp(-1.) + std::exp(1.);
        const double numerator = 0.5 * (std::exp(1.) - std::exp(-1.));
        for (unsigned c = 0; c < kDim; ++c) {
            const auto i = index * kDim + c;
            const double merged = (prefix * tq_test::bf16_to_float(actual[i]) + numerator) / (prefix + window);
            const double golden = (mass * expected[i] + numerator) / (mass + window);
            require(std::isfinite(merged), "nonfinite window merge");
            mixed_error = std::max(mixed_error, std::abs(merged - golden));
        }
    }
    std::printf("stats max_abs=%.9g denom_rel=%.9g lse_abs=%.9g mixed_abs=%.9g\n",
                max_error, sum_error, lse_error, mixed_error);
    require(max_error < 1e-5 && sum_error < 2e-5 && lse_error < 2e-5 && mixed_error < 0.003,
            "E8 stats or exact-window merge differs from unsplit golden");
}

int run(unsigned batch, unsigned context, unsigned splits, unsigned capacity, bool graph, bool invalid, bool compact, bool with_stats)
{
    const unsigned kKvHeads = compact ? 1 : 4;
    require(batch == 1 || batch == 4 || batch == 8, "batch must be 1, 4 or 8");
    require(context <= kMaximumContext, "simulation context exceeds four tiles per sequence");
    require(capacity > 0 && capacity <= 32, "capacity must be in [1,32]");
    require(splits > 0 && splits <= e8_serving::split_capacity(batch, kKvHeads, capacity),
        "split count exceeds the single-wave hardware capacity");
    const auto* model_capacity = std::getenv("TQ_CAMODEL_AIC_CORES");
    if (model_capacity) require(std::stoul(model_capacity) == capacity, "model topology differs from requested capacity");
    camodel::Session session(capacity);
    const auto group_heads = compact || batch == 8 ? 5 : kGroup;
    Plan plan({"e8-serving-short", batch, std::max(1u, context), kKvHeads, group_heads, splits, false}, 64);
    if (context == 0) {
        std::fill(plan.lengths.begin(), plan.lengths.end(), 0);
        std::fill(plan.table.begin(), plan.table.end(), -1);
    }
    const auto cache_blocks = std::max(1u, plan.pages) + 1;
    const auto packet_bytes = std::size_t{cache_blocks} * kKvHeads * packet::kPacketBytes;
    std::vector<std::uint8_t> expected_key(packet_bytes, kUntouched), expected_value(packet_bytes, kUntouched);
    const auto tokens = batch * context + 1;
    const auto rows_per_plane = std::size_t{tokens} * kKvHeads;
    std::vector<std::uint16_t> labels(2 * rows_per_plane * packet::kLabelsPerRow, 0xffff);
    std::vector<float> scales(2 * rows_per_plane, -1.0f);
    std::vector<std::int64_t> slots(tokens, -1);
    for (unsigned seq = 0; seq < batch; ++seq)
        for (unsigned row = 0; row < context; ++row) {
            const auto token = seq * context + row;
            const auto physical = plan.physical(seq, row / kTileRows);
            slots[token] = std::int64_t{physical} * kTileRows + row % kTileRows;
            const auto pattern = plan.pattern_row(seq, row);
            for (unsigned plane = 0; plane < 2; ++plane)
                for (unsigned head = 0; head < kKvHeads; ++head) {
                    const auto input_row = std::size_t{plane} * rows_per_plane + std::size_t{token} * kKvHeads + head;
                    const auto packet_base = (std::size_t{physical} * kKvHeads + head) * packet::kPacketBytes;
                    auto& expected = plane ? expected_value : expected_key;
                    scales[input_row] = row_scale(pattern, head, plane);
                    std::memcpy(expected.data() + packet_base + packet::kScaleOffset + row % kTileRows * sizeof(float),
                        &scales[input_row], sizeof(float));
                    for (unsigned group = 0; group < packet::kLabelsPerRow; ++group) {
                        const auto label = e8_label(pattern, head, plane, group);
                        labels[input_row * packet::kLabelsPerRow + group] = label;
                        const auto byte = packet_base + row % kTileRows * packet::kLabelRowBytes + group * sizeof(label);
                        expected[byte] = static_cast<std::uint8_t>(label);
                        expected[byte + 1] = static_cast<std::uint8_t>(label >> 8);
                    }
                }
        }
    std::vector<float> query(std::size_t{batch} * plan.heads() * kDim, 0.0f);
    if (context != 0)
        for (unsigned seq = 0; seq < batch; ++seq)
            for (unsigned head = 0; head < plan.heads(); ++head)
                query[(std::size_t{seq} * plan.heads() + head) * kDim + query_channel(seq, head)] = query_value(seq, head);
    const e8_serving::DecodeLaunch decode{batch, plan.heads(), kKvHeads, 64, cache_blocks,
        plan.max_pages, splits, capacity, kAttentionScale};
    const auto scratch_layout = e8_serving::scratch_layout(decode);
    require(scratch_layout.bytes != 0, "invalid serving scratch layout");
    require(scratch_layout.tiles <= 4, "serving slice exceeds four tiles");
    camodel::GuardedDeviceBuffer device_labels(aligned(labels.size() * sizeof(labels[0])));
    camodel::GuardedDeviceBuffer device_scales(aligned(scales.size() * sizeof(scales[0])));
    camodel::GuardedDeviceBuffer device_slots(aligned(slots.size() * sizeof(slots[0])));
    camodel::GuardedDeviceBuffer key(aligned(packet_bytes)), value(aligned(packet_bytes));
    camodel::GuardedDeviceBuffer table(aligned(plan.table.size() * sizeof(plan.table[0])));
    camodel::GuardedDeviceBuffer lengths(aligned(plan.lengths.size() * sizeof(plan.lengths[0])));
    camodel::GuardedDeviceBuffer device_query(aligned(query.size() * sizeof(query[0])));
    camodel::GuardedDeviceBuffer output(aligned(query.size() * sizeof(std::uint16_t)));
    camodel::GuardedDeviceBuffer scratch(with_stats ? e8_serving::stats_scratch_bytes(scratch_layout)
                                                     : scratch_layout.bytes);
    std::unique_ptr<camodel::GuardedDeviceBuffer> stats;
    if (with_stats)
        stats = std::make_unique<camodel::GuardedDeviceBuffer>(aligned(batch * plan.heads() * 2 * sizeof(float)));
    const tq_testing::CapturedStreamRuntime runtime{
        nullptr,
        [](void*, void* stream) { return aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL); },
        [](void*, void* stream, void** model) { return aclmdlRICaptureEnd(stream, model); },
        [](void*, void* stream, bool* active) {
            aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
            aclmdlRI borrowed = nullptr;
            const auto result = aclmdlRICaptureGetInfo(stream, &status, &borrowed);
            *active = status != ACL_MODEL_RI_CAPTURE_STATUS_NONE;
            return result;
        },
        [](void*, void* model, void* stream) { return aclmdlRIExecuteAsync(model, stream); },
        [](void*, void* stream) { return aclrtSynchronizeStream(stream); },
        [](void*, void* model) { return aclmdlRIDestroy(model); }};
    tq_testing::CapturedStreamScope stream_scope(session.stream, runtime);
    upload(device_labels, labels);
    upload(device_scales, scales);
    upload(device_slots, slots);
    std::memset(key.host_payload(), kUntouched, packet_bytes);
    std::memset(value.host_payload(), kUntouched, packet_bytes);
    key.upload();
    value.upload();
    upload(table, plan.table);
    upload(lengths, plan.lengths);
    upload(device_query, query);
    const e8_serving::ScatterLaunch scatter{tokens, kKvHeads, 64, cache_blocks, capacity};
    const e8_serving::ScatterBuffers scatter_buffers{device_labels.payload(), device_scales.payload(),
        device_slots.payload(), key.payload(), value.payload()};
    const e8_serving::DecodeBuffers decode_buffers{device_query.payload(), key.payload(), value.payload(),
        table.payload(), lengths.payload(), scratch.payload(), output.payload()};
    const auto launch = [&] {
        launch_e8_scatter(session.stream, &scatter, &scatter_buffers);
        if (stats) launch_e8_serving_decode_stats(session.stream, &decode, &decode_buffers, stats->payload());
        else launch_e8_serving_decode(session.stream, &decode, &decode_buffers);
    };
    Metrics result{};
    const auto verify_output = [&](const Plan& reference_plan, double value_gain, bool neutral) {
        output.download();
        output.assert_guards();
        std::vector<std::uint16_t> actual(query.size());
        std::memcpy(actual.data(), output.host_payload(), actual.size() * sizeof(actual[0]));
        auto expected = neutral ? std::vector<double>(query.size(), 0.0) : attention_reference(reference_plan, Mode::e8, false);
        for (auto& element : expected) element *= value_gain;
        tq_testing::require_e8_neutral_rows(actual, expected);
        if (stats) {
            stats->download();
            stats->assert_guards();
            check_stats(reference_plan, *stats, actual, expected);
        }
        result = metrics(actual, expected);
        require(result.cosine >= 0.99999 && result.relative_l2 < 0.003,
            "E8 serving output differs from frozen unsplit golden");
    };
    launch();
    stream_scope.synchronize();
    verify_output(plan, 1.0, false);
    if (graph) {
        stream_scope.begin_capture();
        launch();
        stream_scope.finish_capture();
        stream_scope.execute();
        stream_scope.synchronize();
        verify_output(plan, 1.0, false);
        for (std::size_t row = rows_per_plane; row < scales.size(); ++row) scales[row] *= 2.0f;
        for (unsigned seq = 0; seq < batch; ++seq) {
            plan.lengths[seq] = context == 0 ? 0 : static_cast<std::int32_t>(std::max(1u, context / 2));
            if (context >= 2 * kTileRows)
                std::swap(plan.table[std::size_t{seq} * plan.max_pages],
                    plan.table[std::size_t{seq} * plan.max_pages + 1]);
        }
        for (unsigned token = 0; token + 1 < tokens; ++token)
            for (unsigned head = 0; head < kKvHeads; ++head) {
                const auto physical_slot = static_cast<std::size_t>(slots[token]);
                const auto offset = (physical_slot / kTileRows * kKvHeads + head) * packet::kPacketBytes +
                    packet::kScaleOffset + physical_slot % kTileRows * sizeof(float);
                const auto scale = scales[rows_per_plane + std::size_t{token} * kKvHeads + head];
                std::memcpy(expected_value.data() + offset, &scale, sizeof(scale));
            }
        upload(device_scales, scales);
        upload(table, plan.table);
        upload(lengths, plan.lengths);
        stream_scope.execute();
        stream_scope.synchronize();
        verify_output(plan, 2.0, false);
    }
    if (invalid) {
        auto remaining = plan;
        auto partly_invalid = plan.table;
        for (unsigned seq = 0; seq < batch; ++seq) {
            const auto pages = ceil_div(static_cast<unsigned>(plan.lengths[seq]), kTileRows);
            const auto first_split_pages = ceil_div(pages, splits);
            const auto skipped_rows = std::min(static_cast<unsigned>(plan.lengths[seq]), first_split_pages * kTileRows);
            remaining.lengths[seq] -= static_cast<std::int32_t>(skipped_rows);
            const auto base = std::size_t{seq} * plan.max_pages;
            partly_invalid[base] = -1;
            for (unsigned page = 0; page + first_split_pages < plan.max_pages; ++page)
                remaining.table[base + page] = plan.table[base + page + first_split_pages];
        }
        upload(table, partly_invalid);
        if (graph) stream_scope.execute();
        else launch();
        stream_scope.synchronize();
        verify_output(remaining, graph ? 2.0 : 1.0, false);
        for (const auto invalid_page : {-1, static_cast<int>(cache_blocks)}) {
            std::vector<std::int32_t> malformed(plan.table.size(), invalid_page);
            upload(table, malformed);
            if (graph) stream_scope.execute();
            else launch();
            stream_scope.synchronize();
            verify_output(plan, 1.0, true);
        }
    }
    stream_scope.close();
    for (auto* buffer : {&device_labels, &device_scales, &device_slots, &key, &value,
            &table, &lengths, &device_query, &output, &scratch}) {
        buffer->download();
        buffer->assert_guards();
    }
    require(std::memcmp(key.host_payload(), expected_key.data(), packet_bytes) == 0,
        "E8 scatter key labels/scales or untouched bytes differ");
    require(std::memcmp(value.host_payload(), expected_value.data(), packet_bytes) == 0,
        "E8 scatter value labels/scales or untouched bytes differ");
    const auto grid = std::min(capacity, batch * kKvHeads * splits);
    std::printf("PASS E8 serving batch=%u kv_heads=%u group=%u context=%u tiles_per_sequence=%u split_k=%u aic=%u grid=%u graph=%u replay_mutations=%u invalid_tables=%u packet_byte_mismatches=0 scale_mismatches=0 guards=PASS drain=PASS",
        batch, kKvHeads, group_heads, context, ceil_div(context, kTileRows), splits, capacity, grid,
        unsigned(graph), unsigned(graph), 3 * unsigned(invalid));
    print_accuracy(result);
    std::putchar('\n');
    return 0;
}
}

int main(int argc, char** argv) try
{
    require(argc >= 5 && argc <= 6, "usage: test_e8_serving B CONTEXT SPLITS AIC [stats|compact|compact-stats|graph|invalid|invalid-graph]");
    const auto mode = argc == 6 ? std::string(argv[5]) : std::string();
    require(mode.empty() || mode == "stats" || mode == "compact-stats" || mode == "compact" || mode == "graph" || mode == "invalid" || mode == "invalid-graph", "invalid test mode");
    return run(static_cast<unsigned>(std::stoul(argv[1])), static_cast<unsigned>(std::stoul(argv[2])),
        static_cast<unsigned>(std::stoul(argv[3])), static_cast<unsigned>(std::stoul(argv[4])),
        mode == "graph" || mode == "invalid-graph", mode == "invalid" || mode == "invalid-graph",
        mode == "compact" || mode == "compact-stats", mode == "stats" || mode == "compact-stats");
} catch (const std::exception& error) {
    std::fprintf(stderr, "E8 short serving failed: %s\n", error.what());
    return 1;
}
