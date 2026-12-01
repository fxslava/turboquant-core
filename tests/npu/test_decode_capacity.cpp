#include "tests/common/camodel_session.hpp"
#include "tests/common/turboquant_test_common.hpp"
#include "src/turboquant/common/turboquant_fused_decode_opt.hpp"
#include "src/turboquant/common/turboquant_capacity.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <cstring>
#include <string>
#include <vector>

namespace {
namespace fd = ascend_micro::fused_decode_opt;
namespace ft = ascend_micro::fused_decode;
namespace tq = vllm_ascend::turboquant;
constexpr unsigned kDim = 256, kPage = 1024, kGroup = 6;
struct Case {
    unsigned batch = 1, kv_heads = 4, page = kPage, context = 16;
    unsigned fused_limit = 4096, splits = 0, launches = 1, capacity = 28;
    bool raw = true, queued = false, dummy = false, reject = false;
};
float value_scale(unsigned token, unsigned head)
{
    constexpr int kScaleExponent = -6;
    return std::ldexp(static_cast<float>(2 * token + 1), static_cast<int>(head) + kScaleExponent);
}

template<class T>
void upload(camodel::GuardedDeviceBuffer& buffer, const std::vector<T>& data)
{
    camodel::require(data.size() * sizeof(T) <= buffer.payload_bytes, "upload bounds");
    std::memcpy(buffer.host_payload(), data.data(), data.size() * sizeof(T));
    buffer.upload();
}

unsigned model_cores()
{
#if defined(TQ_CAPACITY_SIM)
    const auto* configured = std::getenv("TQ_CAMODEL_AIC_CORES");
    camodel::require(configured != nullptr, "use wsl_docker.sh --model-cores for capacity simulation");
    const auto cores = static_cast<unsigned>(std::stoul(configured));
    camodel::require(cores > 0 && cores <= 32, "invalid model topology");
    std::ifstream input("/usr/local/Ascend/cann-9.2.1/x86_64-linux/simulator/dav_3510/lib/config_stars.json");
    camodel::require(input.good(), "cannot read actual model config");
    const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const auto field = [&text](const char* key) {
        const auto start = text.find(std::string("\"") + key + "\"");
        camodel::require(start != std::string::npos, "missing model topology field");
        const auto colon = text.find(':', start);
        camodel::require(colon != std::string::npos, "malformed model topology field");
        return static_cast<unsigned>(std::stoul(text.substr(colon + 1)));
    };
    camodel::require(field("num_aic") == cores && field("num_aiv") == 2 * cores,
        "wrapper budget does not match actual model topology");
    return cores;
#else
    return 0;
#endif
}

int run(const Case& test)
{
    const auto context = test.context, kv_heads = test.kv_heads, page = test.page;
    const auto splits = test.splits, fused_limit = test.fused_limit;
    const bool raw = test.raw, queued = test.queued;
    const bool zero_query = test.dummy;
    camodel::require(context > 0 && context <= 65536, "context must be in [1,65536]");
    camodel::require(test.batch > 0 && test.batch <= 4, "batch must be in [1,4]");
    camodel::require(kv_heads > 0 && kv_heads <= fd::kMaxKvHeads, "unsupported KV head count");
    camodel::require(splits <= fd::kMaxSplits, "unsupported explicit split count");
    camodel::require(fused_limit <= 65536, "fused limit must be in [0,65536]");
    camodel::require(page == 128 || page == kPage, "page must be 128 or 1024");
    camodel::require(test.launches > 0 && test.launches <= 2, "launches must be 1 or 2");
    const auto configured_model_cores = model_cores();
    camodel::Session session(configured_model_cores);
    const auto capacity = ft::decode_hardware_capacity(0, session.stream);
    camodel::require(test.capacity == 0 || test.capacity == capacity, "unexpected effective core capacity");
    camodel::require(configured_model_cores == 0 || configured_model_cores == capacity, "quota differs from model topology");
    fd::Launch c;
    c.tokens = test.batch;
    c.heads = kv_heads * kGroup;
    c.kv_heads = kv_heads;
    c.block_size = page;
    c.max_blocks = (context + page - 1) / page;
    c.splits = splits ? splits : 1;
    c.fused_context_limit = fused_limit;
    c.heads_per_task = kGroup;
    c.num_blocks = c.tokens * c.max_blocks + 1;
    c.aic_core_count = 0;
    c.element_type = 1;
    c.decode_unpack = static_cast<unsigned>(tq::DecodeUnpack::kLloydMaxLut);
    c.prologue_vectors_per_block = 1;
    c.output_stage = raw ? 1 : 0;
    const auto plan = splits ? ft::decode_explicit_capacity_plan(ft::decode_tiling_request(c), capacity) :
        ft::decode_capacity_plan(ft::decode_tiling_request(c), capacity);
    camodel::require(plan.valid, "capacity planner rejected case");
    const auto split = plan.launch;
    c.splits = plan.request.splits;
    c.grid = split.grid;
    c.tasks_per_block = split.tasks_per_block;
    c.reduce_tasks_per_block = split.reduce_tasks_per_block;
    c.prologue_vectors_per_block = split.prologue_vectors_per_block;
    std::int64_t cube_cores = 0, vector_cores = 0;
    const auto cube_status = aclrtGetDeviceInfo(0, ACL_DEV_ATTR_AICORE_CORE_NUM, &cube_cores);
    const auto vector_status = aclrtGetDeviceInfo(0, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector_cores);
    std::printf("DEVICE soc=%s cube_status=%d cube_cores=%lld vector_status=%d vector_cores=%lld\n",
        aclrtGetSocName(), static_cast<int>(cube_status), static_cast<long long>(cube_cores),
        static_cast<int>(vector_status), static_cast<long long>(vector_cores));
    if (cube_status == ACL_SUCCESS) camodel::require(cube_cores >= c.grid, "grid exceeds reported Cube cores");
    if (vector_status == ACL_SUCCESS) camodel::require(vector_cores >= 2 * c.grid, "grid exceeds reported Vector cores");
    std::vector<std::int32_t> lens(c.tokens, test.dummy ? 0 : static_cast<std::int32_t>(context));
    std::vector<std::int32_t> table(c.tokens * c.max_blocks, -1);
    if (!test.dummy) {
        for (unsigned token = 0; token < c.tokens; ++token)
            for (unsigned p = 0; p < c.max_blocks; ++p)
                table[token * c.max_blocks + p] = static_cast<int>((token + 1) * c.max_blocks - p);
    }
    const auto tiling_words = ft::decode_tiling_words(c.tokens, c.splits, c.grid);
    camodel::require(tiling_words == plan.tiling_words, "planner tiling size mismatch");
    std::vector<ft::TurboQuantDecodeTilingData> words(
        (tiling_words + ft::kDecodeTilingWords - 1) / ft::kDecodeTilingWords);
    camodel::require(ft::build_decode_tiling(plan.request, lens.data(),
        table.data(), words.data()) == ft::DecodeTilingStatus::kOk, "tiling failed");
    if (!test.dummy) camodel::require(words[0].tiles_per_page_shift == (page == kPage ? 4 : 1), "host descriptor uses an incorrect page shift");
    if (!test.dummy && context <= page)
        camodel::require(words[0].num_tiles == (context + ft::kDecodeTileRows - 1) / ft::kDecodeTileRows &&
            words[0].tail_rows == context % ft::kDecodeTileRows,
            "host descriptor does not cover the requested page geometry");
    std::vector<std::int8_t> packed(std::size_t{c.num_blocks} * page * kv_heads * kDim / 2, 0);
    std::vector<float> scales(std::size_t{c.num_blocks} * page * tq::NzScaleSlotFloats(kv_heads), 100.0f);
    if (!test.dummy) {
        for (unsigned token = 0; token < c.tokens; ++token) {
            for (unsigned row = 0; row < context; ++row) {
                const unsigned physical = static_cast<unsigned>(table[token * c.max_blocks + row / page]);
                const auto slot = std::size_t{physical} * page + row % page;
                for (unsigned h = 0; h < kv_heads; ++h) {
                    scales[slot * tq::NzScaleSlotFloats(kv_heads) + h] = 1;
                    scales[slot * tq::NzScaleSlotFloats(kv_heads) + kv_heads + h] = value_scale(token, h);
                }
            }
        }
    }
    using Lm = tq::TurboQuantLloydMaxTraits<tq::TurboQuantMode::KV4_FP8>;
    std::vector<float> modes(std::begin(Lm::kCentroids), std::end(Lm::kCentroids));
    const std::size_t vectors = std::size_t{c.tokens} * c.heads * kDim;
    camodel::require(vectors == plan.query_rot_floats, "planner query size mismatch");
    std::vector<float> query(vectors, 0), signs(kDim, 1);
    std::vector<std::int32_t> basis_pool(9 * kDim + 16, 0);
    std::vector<std::uint16_t> hadamard(16 * 16, 0);
    constexpr float kRawQuery = 0.5f;
    constexpr float kRotatedQuery = 8.0f;
    if (!zero_query) {
        for (unsigned head = 0; head < c.tokens * c.heads; ++head) query[head * kDim] = kRotatedQuery;
    }
    std::vector<std::uint16_t> raw_query(vectors,
        zero_query ? 0 : tq_test::float_to_bf16_rne(kRawQuery));
    camodel::GuardedDeviceBuffer q(query.size() * 4), k(packed.size()), v(packed.size()),
        s(scales.size() * 4), bt((table.size() * 4 + 31) / 32 * 32), lengths(32),
        lut(tq::kMinBurstBytes), tiling(words.size() * sizeof(ft::TurboQuantDecodeTilingData)), output(vectors * 2),
        work(plan.workspace_floats * sizeof(float)),
        rq(raw_query.size() * 2), pi(kDim * 4),
        basis(basis_pool.size() * 4), h16(hadamard.size() * 2);
    constexpr float kUnwrittenQuery = 65536.0f;
    if (!raw) upload(q, query);
    upload(k, packed); upload(v, packed); upload(s, scales);
    upload(bt, table); upload(lengths, lens); upload(lut, modes); upload(tiling, words);
    upload(rq, raw_query); upload(pi, signs);
    upload(basis, basis_pool); upload(h16, hadamard);
    fd::Buffers buffers{q.payload(), k.payload(), v.payload(), s.payload(), bt.payload(),
        lengths.payload(), lut.payload(), work.payload(), output.payload(), tiling.payload()};
    std::printf("START batch=%u page=%u context=%u kv_heads=%u group=6 raw=%u grid=%u splits=%u dummy=%u queued=%u capacity=%u model_cores=%u budget=%u\n",
        c.tokens, page, context, kv_heads, raw, c.grid, c.splits, test.dummy, queued, capacity, configured_model_cores, c.aic_core_count);
    std::printf("TILING tokens=%u heads=%u tasks_per_block=%u reduce_tasks_per_block=%u prologue_vectors=%u words=%zu fused_limit=%u\n",
        c.tokens, c.heads, c.tasks_per_block, c.reduce_tasks_per_block, c.prologue_vectors_per_block, tiling_words,
        c.fused_context_limit);
    std::fflush(stdout);
    fd::RawQueryBuffers raw_buffers{rq.payload(), pi.payload(), basis.payload(), h16.payload(), nullptr, buffers};
    if (test.reject) {
        c.grid = capacity + 1;
        try {
            launch_fused_decode_opt_raw_query(session.stream, &c, &raw_buffers);
        } catch (const std::invalid_argument& error) {
            camodel::require(std::strstr(error.what(), "capacity") != nullptr, "unexpected launch rejection");
            std::puts("PASS rejected oversubscribed grid before launch");
            return 0;
        }
        throw std::runtime_error("oversubscribed launch was not rejected");
    }
    const unsigned kLaunches = test.launches;
    for (unsigned launch = 0; launch < kLaunches; ++launch) {
        if (!queued || launch == 0) {
            if (raw) upload(q, std::vector<float>(vectors, kUnwrittenQuery));
            upload(output, std::vector<std::uint16_t>(vectors, 0x7fc1));
            upload(work, std::vector<std::uint32_t>(work.payload_bytes / 4, 0x7fc10000));
        }
        if (raw) {
            launch_fused_decode_opt_raw_query(session.stream, &c, &raw_buffers);
        } else {
            launch_fused_decode_opt(session.stream, &c, &buffers);
        }
        if (queued) {
            std::printf("ENQUEUED launch=%u\n", launch + 1);
            std::fflush(stdout);
            if (launch + 1 < kLaunches) continue;
        }
        camodel::check(aclrtSynchronizeStream(session.stream), "decode synchronize");
        output.download();
        q.download();
        const auto* rotated = static_cast<const float*>(q.host_payload());
        for (std::size_t i = 0; i < vectors; ++i)
            camodel::require(rotated[i] == query[i], "query rotation mismatch or incomplete prologue coverage");
        const auto* out = static_cast<const std::uint16_t*>(output.host_payload());
        for (std::size_t i = 0; i < vectors; ++i) {
            const auto token = static_cast<unsigned>(i / (c.heads * kDim));
            const auto head = static_cast<unsigned>((i / kDim) % c.heads);
            const float mean = test.dummy ? 0 : Lm::kCentroids[8] * value_scale(token, head / kGroup);
            const float expected = raw ? (i % kDim == 0 ? 16 * mean : 0) : mean;
            const float actual = tq_test::bf16_to_float(out[i]);
            const bool matches = out[i] == tq_test::float_to_bf16_rne(expected);
            if (!matches) {
                std::fprintf(stderr, "output[%zu] actual=%g expected=%g\n", i, actual, expected);
                throw std::runtime_error("LM4 reference mismatch");
            }
        }
        for (auto* buffer : {&q, &k, &v, &s, &bt, &lengths, &lut, &tiling, &output, &work, &rq, &pi, &basis, &h16}) {
            const auto before = buffer->host;
            buffer->download();
            buffer->assert_guards();
            if ((buffer != &q || !raw) && buffer != &work && buffer != &output)
                camodel::require(buffer->host == before, "decode modified input");
        }
        if (queued) std::printf("COMPLETE queued_launches=%u final_state_validated=1\n", kLaunches);
        else std::printf("COMPLETE launch=%u validated=1\n", launch + 1);
        std::fflush(stdout);
    }
    std::puts("PASS capacity LM4 decode exact distinct-head reference and guards");
    return 0;
}
}

int main(int argc, char** argv)
{
    try {
        Case test;
        if (argc > 1) test.batch = static_cast<unsigned>(std::stoul(argv[1]));
        if (argc > 2) test.kv_heads = static_cast<unsigned>(std::stoul(argv[2]));
        if (argc > 3) test.page = static_cast<unsigned>(std::stoul(argv[3]));
        if (argc > 4) test.context = static_cast<unsigned>(std::stoul(argv[4]));
        if (argc > 5) test.raw = std::strcmp(argv[5], "raw") == 0;
        if (argc > 6) test.fused_limit = static_cast<unsigned>(std::stoul(argv[6]));
        if (argc > 7) test.splits = static_cast<unsigned>(std::stoul(argv[7]));
        if (argc > 8) test.launches = static_cast<unsigned>(std::stoul(argv[8]));
        if (argc > 9) test.queued = std::strcmp(argv[9], "queued") == 0;
        if (argc > 10) test.dummy = std::strcmp(argv[10], "dummy") == 0;
        if (argc > 11) test.capacity = static_cast<unsigned>(std::stoul(argv[11]));
        if (argc > 12) test.reject = std::strcmp(argv[12], "reject") == 0;
        return run(test);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL page1024: %s\n", e.what());
        return 1;
    }
}
