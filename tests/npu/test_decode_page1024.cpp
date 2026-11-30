#include "tests/common/camodel_session.hpp"
#include "tests/common/turboquant_test_common.hpp"
#include "src/turboquant/common/turboquant_fused_decode_opt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
namespace fd = ascend_micro::fused_decode_opt;
namespace ft = ascend_micro::fused_decode;
namespace tq = vllm_ascend::turboquant;
constexpr unsigned kDim = 256, kPage = 1024, kGroup = 6, kSplits = 8;

template<class T>
void upload(camodel::GuardedDeviceBuffer& buffer, const std::vector<T>& data)
{
    camodel::require(data.size() * sizeof(T) <= buffer.payload_bytes, "upload bounds");
    std::memcpy(buffer.host_payload(), data.data(), data.size() * sizeof(T));
    buffer.upload();
}

int run(unsigned context, unsigned kv_heads, bool raw, bool padded, unsigned splits, bool zero_query,
        unsigned fused_limit, unsigned page, bool queued)
{
    camodel::require(context > 0 && context <= 65536, "context must be in [1,65536]");
    camodel::require(kv_heads == 1 || kv_heads == 4, "KV heads must be 1 or 4");
    camodel::require(splits > 0 && splits <= kSplits, "splits must be in [1,8]");
    camodel::require(fused_limit <= 65536, "fused limit must be in [0,65536]");
    camodel::require(page == 128 || page == kPage, "page must be 128 or 1024");
    camodel::Session session;
    fd::Launch c;
    c.tokens = padded ? 2 : 1;
    c.heads = kv_heads * kGroup;
    c.kv_heads = kv_heads;
    c.block_size = page;
    c.max_blocks = (context + page - 1) / page;
    c.splits = splits;
    c.fused_context_limit = fused_limit;
    c.heads_per_task = kGroup;
    c.num_blocks = c.max_blocks + 1;
    c.element_type = 1;
    c.decode_unpack = static_cast<unsigned>(tq::DecodeUnpack::kLloydMaxLut);
    c.prologue_vectors_per_block = 1;
    c.output_stage = raw ? 1 : 0;
    const auto split = ft::decode_launch_split(ft::decode_tiling_request(c), 32);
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
    std::vector<std::int32_t> lens(c.tokens, 0);
    lens[0] = static_cast<std::int32_t>(context);
    std::vector<std::int32_t> table(c.tokens * c.max_blocks, -1);
    for (unsigned p = 0; p < c.max_blocks; ++p) table[p] = static_cast<int>(c.max_blocks - p);
    const auto tiling_words = ft::decode_tiling_words(c.tokens, c.splits, c.grid);
    std::vector<ft::TurboQuantDecodeTilingData> words(
        (tiling_words + ft::kDecodeTilingWords - 1) / ft::kDecodeTilingWords);
    camodel::require(ft::build_decode_tiling(ft::decode_tiling_request(c), lens.data(),
        table.data(), words.data()) == ft::DecodeTilingStatus::kOk, "tiling failed");
    camodel::require(words[0].tiles_per_page_shift == (page == kPage ? 4 : 1), "host descriptor uses an incorrect page shift");
    if (context <= page)
        camodel::require(words[0].num_tiles == (context + ft::kDecodeTileRows - 1) / ft::kDecodeTileRows &&
            words[0].tail_rows == context % ft::kDecodeTileRows,
            "host descriptor does not cover the requested page geometry");
    std::vector<std::int8_t> packed(std::size_t{c.num_blocks} * page * kv_heads * kDim / 2, 0);
    std::vector<float> scales(std::size_t{c.num_blocks} * page * tq::NzScaleSlotFloats(kv_heads), 100.0f);
    double sum = 0;
    for (unsigned row = 0; row < context; ++row) {
        const unsigned physical = static_cast<unsigned>(table[row / page]);
        const auto slot = std::size_t{physical} * page + row % page;
        const float value_scale = static_cast<float>(1 + row / 64 % 3);
        sum += value_scale;
        for (unsigned h = 0; h < kv_heads; ++h) {
            scales[slot * tq::NzScaleSlotFloats(kv_heads) + h] = 1;
            scales[slot * tq::NzScaleSlotFloats(kv_heads) + kv_heads + h] = value_scale;
        }
    }
    using Lm = tq::TurboQuantLloydMaxTraits<tq::TurboQuantMode::KV4_FP8>;
    std::vector<float> modes(std::begin(Lm::kCentroids), std::end(Lm::kCentroids));
    const std::size_t vectors = std::size_t{c.tokens} * c.heads * kDim;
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
        work(vectors / kDim * c.splits * (kDim + tq::kPartialTail) * 4),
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
    std::printf("START page=%u context=%u kv_heads=%u group=6 raw=%u grid=%u splits=%u padded=%u zero_query=%u queued=%u\n",
        page, context, kv_heads, raw, c.grid, c.splits, padded, zero_query, queued);
    std::printf("TILING tokens=%u heads=%u tasks_per_block=%u reduce_tasks_per_block=%u prologue_vectors=%u words=%zu fused_limit=%u\n",
        c.tokens, c.heads, c.tasks_per_block, c.reduce_tasks_per_block, c.prologue_vectors_per_block, tiling_words,
        c.fused_context_limit);
    std::fflush(stdout);
    fd::RawQueryBuffers raw_buffers{rq.payload(), pi.payload(), basis.payload(), h16.payload(), nullptr, buffers};
    constexpr unsigned kLaunches = 2;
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
        const float mean = static_cast<float>(sum / context) * Lm::kCentroids[8];
        constexpr unsigned kExactContextRows = 64;
        for (std::size_t i = 0; i < vectors; ++i) {
            const float expected = i >= std::size_t{c.heads} * kDim ? 0 :
                raw ? (i % kDim == 0 ? 16 * mean : 0) : mean;
            const float actual = tq_test::bf16_to_float(out[i]);
            const bool matches = context <= kExactContextRows ? out[i] == tq_test::float_to_bf16_rne(expected) :
                std::isfinite(actual) && std::abs(actual - expected) <= std::max(0.002f, std::abs(expected) * 0.025f);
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
    std::puts("PASS page1024 LM4 decode reference, empty request and guards");
    return 0;
}
}

int main(int argc, char** argv)
{
    try {
        return run(argc > 1 ? static_cast<unsigned>(std::stoul(argv[1])) : 16,
                   argc > 2 ? static_cast<unsigned>(std::stoul(argv[2])) : 4,
                   argc <= 3 || std::strcmp(argv[3], "raw") == 0,
                   argc > 4 && std::strcmp(argv[4], "padded") == 0,
                   argc > 5 ? static_cast<unsigned>(std::stoul(argv[5])) : kSplits,
                   argc > 6 && std::strcmp(argv[6], "zero") == 0,
                   argc > 7 ? static_cast<unsigned>(std::stoul(argv[7])) : fd::Launch{}.fused_context_limit,
                   argc > 8 ? static_cast<unsigned>(std::stoul(argv[8])) : kPage,
                   argc > 9 && std::strcmp(argv[9], "queued") == 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL page1024: %s\n", e.what());
        return 1;
    }
}
