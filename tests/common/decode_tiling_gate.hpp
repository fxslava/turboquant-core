/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// THE HOST TILING GATE for the fused decode.
//
// Everything the device would otherwise derive on the scalar unit is built on the host, so this
// is where it is checked. Three things, and the first two are equivalences rather than spot
// values:
//
//   1. the dispatch odometer reproduces, for every task id of every grid block, exactly the
//      (token, kv head, split, chunk) the six integer div/mods in the device cursor would have
//      computed -- which is the one way to know the task STREAM is unchanged;
//   2. the same for the reduction cursors and the two vector subcores' halves;
//   3. the descriptors' tile counts, live tails and page spans, against the closed form a page
//      walk would produce.
//
// And the refusals: the geometries the closed-form cursor cannot express are rejected on the
// host rather than approximated on the device.
//
// Device-free, CANN-free, runs in milliseconds, and it is NOT kernel evidence: it checks that
// the HOST computes what the device reads, not that the device reads it correctly. A bounded
// CAModel ladder is what checks that.

#pragma once
#include "../../src/turboquant/common/turboquant_tiling.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tiling_gate {
namespace fdt = ascend_micro::fused_decode;

inline void require(bool ok)
{
    if (!ok) throw std::runtime_error("fused decode host tiling gate");
}


struct Geometry {
    unsigned tokens, heads, kv_heads, splits, heads_per_task, block_size, max_blocks, context;
    unsigned fused_limit;
};

inline void check_dispatch(const Geometry& g)
{
    const unsigned group = g.heads / g.kv_heads;
    const unsigned per_task = g.heads_per_task > group ? group : g.heads_per_task;
    const unsigned chunks = (group + per_task - 1) / per_task;
    const unsigned tasks = g.tokens * g.kv_heads * g.splits * chunks;
    const unsigned reduce_total = g.tokens * g.heads;
    for (unsigned tasks_per_block = 1; tasks_per_block <= 8; ++tasks_per_block) {
        const unsigned grid = (tasks + tasks_per_block - 1) / tasks_per_block;
        if (!grid || grid > 32) continue;
        const unsigned reduce_per_block = (reduce_total + grid - 1) / grid;
        fdt::DecodeTilingRequest r;
        r.tokens = g.tokens; r.num_heads = g.heads; r.num_kv_heads = g.kv_heads;
        r.block_size = g.block_size; r.max_blocks = g.max_blocks; r.splits = g.splits;
        r.heads_per_task = g.heads_per_task; r.tasks_per_block = tasks_per_block;
        r.reduce_tasks_per_block = reduce_per_block; r.grid = grid;
        r.fused_context_limit = g.fused_limit;
        std::vector<std::int32_t> lengths(g.tokens, static_cast<std::int32_t>(g.context));
        std::vector<std::int32_t> table(std::size_t(g.tokens) * g.max_blocks);
        for (unsigned t = 0; t < g.tokens; ++t)
            for (unsigned b = 0; b < g.max_blocks; ++b)
                table[std::size_t(t) * g.max_blocks + b] =
                    static_cast<std::int32_t>(2 * (t * g.max_blocks + b) + 1);
        std::vector<std::uint32_t> image(
            fdt::decode_tiling_words(r.tokens, r.splits, r.grid), 0xCDu);
        require(fdt::build_decode_tiling(r, lengths.data(), table.data(), image.data()) ==
                fdt::DecodeTilingStatus::kOk);

        const auto* dispatch = reinterpret_cast<const fdt::TurboQuantDecodeDispatch*>(
            image.data() + fdt::decode_dispatch_word_base(r.tokens, r.splits));
        for (unsigned block = 0; block < grid; ++block) {
            // 1. The odometer, walked from the record, against the divisions it stands for.
            unsigned start = block * tasks_per_block;
            if (start > tasks) start = tasks;
            fdt::TurboQuantDecodeDispatch cursor = dispatch[block];
            unsigned end = block * tasks_per_block + tasks_per_block;
            if (end > tasks) end = tasks;
            for (unsigned id = start; id < end; ++id) {
                const unsigned chunk = id % chunks;
                const unsigned split_task = id / chunks;
                const unsigned split = split_task % g.splits;
                const unsigned token_kv = split_task / g.splits;
                require(cursor.chunk == chunk && cursor.split == split &&
                        cursor.kv_head == token_kv % g.kv_heads &&
                        cursor.token == token_kv / g.kv_heads);
                if (++cursor.chunk == chunks) {
                    cursor.chunk = 0;
                    if (++cursor.split == g.splits) {
                        cursor.split = 0;
                        if (++cursor.kv_head == g.kv_heads) { cursor.kv_head = 0; ++cursor.token; }
                    }
                }
            }
            // 2. Both reduction halves, against `task / numHeads` and `task % numHeads`.
            unsigned r_start = block * reduce_per_block;
            unsigned r_end = r_start + reduce_per_block;
            if (r_end > reduce_total) r_end = reduce_total;
            const unsigned lo = r_start < r_end ? r_start : r_end;
            const unsigned half = r_end > r_start ? (r_end - r_start + 1) / 2 : 0;
            require(dispatch[block].reduce_token == lo / g.heads &&
                    dispatch[block].reduce_head == lo % g.heads &&
                    dispatch[block].reduce_token_hi == (lo + half) / g.heads &&
                    dispatch[block].reduce_head_hi == (lo + half) % g.heads);
        }
    }
}

// The closed form, against an explicit page walk.
inline unsigned walk_tiles(unsigned block_start, unsigned block_end, unsigned block_size, unsigned context)
{
    unsigned tiles = 0;
    for (unsigned b = block_start; b < block_end; ++b) {
        unsigned rows = block_size;
        const unsigned consumed = b * block_size;
        if (consumed >= context) continue;
        if (consumed + rows > context) rows = context - consumed;
        tiles += (rows + 63) / 64;
    }
    return tiles;
}

inline void check_descriptors(const Geometry& g)
{
    fdt::DecodeTilingRequest r;
    r.tokens = g.tokens; r.num_heads = g.heads; r.num_kv_heads = g.kv_heads;
    r.block_size = g.block_size; r.max_blocks = g.max_blocks; r.splits = g.splits;
    r.heads_per_task = g.heads_per_task; r.tasks_per_block = 1;
    r.reduce_tasks_per_block = g.tokens * g.heads; r.grid = 1;
    r.fused_context_limit = g.fused_limit;
    std::vector<std::int32_t> lengths(g.tokens, static_cast<std::int32_t>(g.context));
    std::vector<std::uint32_t> image(fdt::decode_tiling_words(r.tokens, r.splits, r.grid), 0);
    require(fdt::build_decode_tiling(r, lengths.data(), nullptr, image.data()) ==
            fdt::DecodeTilingStatus::kOk);
    const auto* d = reinterpret_cast<const fdt::TurboQuantDecodeTilingData*>(image.data());
    const unsigned seq_blocks = (g.context + g.block_size - 1) / g.block_size;
    const bool fused = g.splits <= 1 || g.context <= g.fused_limit;
    const unsigned per_split = fused ? seq_blocks : (seq_blocks + g.splits - 1) / g.splits;
    unsigned total = 0;
    for (unsigned token = 0; token < g.tokens; ++token)
        for (unsigned split = 0; split < g.splits; ++split) {
            const auto& e = d[token * g.splits + split];
            unsigned expect = 0, tail = 0, span = 0, start = split * per_split;
            if (!(fused && split) && start < seq_blocks) {
                unsigned block_end = start + per_split;
                if (block_end > seq_blocks) block_end = seq_blocks;
                expect = walk_tiles(start, block_end, g.block_size, g.context);
                unsigned rows_end = block_end * g.block_size;
                if (rows_end > g.context) rows_end = g.context;
                tail = rows_end > start * g.block_size ? (rows_end - start * g.block_size) % 64 : 0;
                span = expect ? block_end - start : 0;
            }
            require(e.num_tiles == expect);
            require(e.tail_rows == tail);
            require(e.regular_tiles == expect - (tail ? 1u : 0u));
            require(e.blocks_in_split == span);
            require(!expect || e.block_start_idx == start);
            require(e.tile_origin == 0);
            require(e.head_dim == 256 && e.split_k == g.splits);
            require(e.group_heads == g.heads / g.kv_heads);
            require((1u << e.tiles_per_page_shift) * 64u == g.block_size);
            require(((e.flags & fdt::kDecodeSplitLive) != 0) == (expect != 0));
            require(((e.flags & fdt::kDecodeSplitCarriesTail) != 0) == (tail != 0));
            total += e.num_tiles;
        }
    // Every live row of every token is covered exactly once, whatever the split count.
    require(total == g.tokens * ((g.context + 63) / 64));
}

inline void check_capacity_case(unsigned capacity, unsigned tokens, unsigned kv_heads,
                                unsigned group_heads, unsigned block_size)
{
    fdt::DecodeTilingRequest input;
    input.tokens = tokens;
    input.num_kv_heads = kv_heads;
    input.num_heads = kv_heads * group_heads;
    input.heads_per_task = group_heads < 16 ? group_heads : 16;
    input.block_size = block_size;
    input.max_blocks = 128;
    input.splits = 8;
    const auto plan = fdt::decode_capacity_plan(input, capacity);
    require(plan.valid && plan.request.balanced_dispatch);
    if (!tokens) {
        require(plan.launch.grid == 0 && plan.request.grid == 0);
        require(plan.tiling_words == 0 && plan.workspace_floats == 0 && plan.query_rot_floats == 0);
        return;
    }
    const unsigned workers = tokens * kv_heads;
    const unsigned expected_splits = workers >= capacity ? 1 : capacity / workers;
    const unsigned expected_grid = workers >= capacity ? capacity : workers * expected_splits;
    require(plan.request.splits == expected_splits && plan.launch.grid == expected_grid);
    require(plan.request.grid == expected_grid && expected_grid <= capacity);
    require(plan.request.tasks_per_block == plan.launch.tasks_per_block);
    require(plan.request.reduce_tasks_per_block == plan.launch.reduce_tasks_per_block);
    require(plan.tiling_words == std::size_t(tokens) * expected_splits * 16 + expected_grid * 8);
    require(plan.workspace_floats == std::size_t(tokens) * input.num_heads * expected_splits * 272);
    require(plan.query_rot_floats == std::size_t(tokens) * input.num_heads * 256);

    std::vector<std::int32_t> lengths(tokens);
    for (unsigned token = 0; token < tokens; ++token)
        lengths[token] = token % 3 == 0 ? 16 : token % 3 == 1 ? 0 : 8193;
    constexpr std::uint32_t guard = 0xC0FFEEu;
    std::vector<std::uint32_t> image(plan.tiling_words + 16, guard);
    require(fdt::build_decode_tiling(plan.request, lengths.data(), nullptr, image.data()) ==
            fdt::DecodeTilingStatus::kOk);
    for (std::size_t i = plan.tiling_words; i < image.size(); ++i) require(image[i] == guard);

    const unsigned chunks = (group_heads + input.heads_per_task - 1) / input.heads_per_task;
    const unsigned tasks = workers * expected_splits * chunks;
    require(plan.launch.tasks == tasks && plan.launch.chunks_per_group == chunks);
    std::vector<unsigned> visits(tasks, 0), prologue(tokens * input.num_heads, 0);
    const auto* dispatch = reinterpret_cast<const fdt::TurboQuantDecodeDispatch*>(
        image.data() + fdt::decode_dispatch_word_base(tokens, expected_splits));
    for (unsigned block = 0; block < expected_grid; ++block) {
        const unsigned cursor_id =
            (((dispatch[block].token * kv_heads + dispatch[block].kv_head) * expected_splits +
               dispatch[block].split) * chunks + dispatch[block].chunk);
        const unsigned begin = block * (tasks / expected_grid) +
            (block < tasks % expected_grid ? block : tasks % expected_grid);
        const unsigned count = tasks / expected_grid + (block < tasks % expected_grid ? 1u : 0u);
        require(cursor_id == begin);
        if (tasks >= expected_grid) require(count > 0);
        require(count <= plan.launch.tasks_per_block);
        const auto range = fdt::decode_balanced_range(tasks, expected_grid, block);
        require(range.begin == begin && range.count == count);
        for (unsigned id = cursor_id; id < cursor_id + count; ++id) ++visits[id];
        for (unsigned offset = 0; offset < plan.launch.prologue_vectors_per_block; ++offset) {
            const unsigned id = block * plan.launch.prologue_vectors_per_block + offset;
            if (id < prologue.size()) ++prologue[id];
        }
    }
    for (const auto count : visits) require(count == 1);
    for (const auto count : prologue) require(count == 1);
    for (unsigned token = 0; token < tokens; ++token) {
        unsigned tiles = 0;
        for (unsigned split = 0; split < expected_splits; ++split) {
            const auto* descriptor = reinterpret_cast<const fdt::TurboQuantDecodeTilingData*>(
                image.data() + (token * expected_splits + split) * fdt::kDecodeTilingWords);
            require(descriptor->split_k == expected_splits);
            require((descriptor->flags & fdt::kDecodeBalancedDispatch) != 0);
            tiles += descriptor->num_tiles;
        }
        require(tiles == (static_cast<unsigned>(lengths[token]) + 63) / 64);
    }
}

inline void check_capacity_plans()
{
    for (const unsigned capacity : {28u, 32u, 36u, 64u})
        for (const unsigned block : {128u, 1024u})
            for (const unsigned kv : {1u, 2u, 4u, 8u})
                for (const unsigned batch : {0u, 1u, 2u, 3u, 7u, 8u, 16u, 32u, 64u, 128u})
                    check_capacity_case(capacity, batch, kv, 6, block);
    check_capacity_case(28, 1, 4, 17, 1024);
    check_capacity_case(32, 3, 4, 17, 128);
    fdt::DecodeTilingRequest r;
    r.num_heads = 24;
    r.num_kv_heads = 4;
    r.heads_per_task = 6;
    auto plan = fdt::decode_capacity_plan(r, 28);
    require(plan.valid && plan.request.splits == 7 && plan.launch.grid == 28);
    std::int32_t zero_length = 0;
    std::vector<std::uint32_t> dummy_image(plan.tiling_words, UINT32_MAX);
    require(fdt::build_decode_tiling(plan.request, &zero_length, nullptr, dummy_image.data()) ==
            fdt::DecodeTilingStatus::kOk);
    for (unsigned split = 0; split < plan.request.splits; ++split)
        require(dummy_image[split * fdt::kDecodeTilingWords + fdt::kTilingWordNumTiles] == 0 &&
                dummy_image[split * fdt::kDecodeTilingWords + fdt::kTilingWordFlags] ==
                    fdt::kDecodeBalancedDispatch);
    r.num_heads = 68;
    r.heads_per_task = 16;
    r.splits = 3;
    plan = fdt::decode_explicit_capacity_plan(r, 28);
    require(plan.valid && plan.request.splits == 3 && plan.launch.grid == 12 &&
            plan.launch.tasks == 24 && plan.launch.tasks_per_block == 2);
    r.splits = 0;
    require(!fdt::decode_explicit_capacity_plan(r, 28).valid);
    r.num_heads = 24;
    r.heads_per_task = 6;
    r.tokens = 8;
    plan = fdt::decode_capacity_plan(r, 28);
    require(plan.valid && plan.request.splits == 1 && plan.launch.grid == 28 &&
            plan.launch.tasks_per_block == 2);
    require(!fdt::decode_capacity_plan(r, 0).valid);
    r.tokens = UINT32_MAX;
    require(!fdt::decode_capacity_plan(r, 28).valid);
    r.tokens = 1;
    r.num_kv_heads = 0;
    require(!fdt::decode_capacity_plan(r, 28).valid);
    r.num_kv_heads = 4;
    r.block_size = 192;
    require(!fdt::decode_capacity_plan(r, 28).valid);
    r.block_size = 128;
    require(!fdt::decode_capacity_plan(r, UINT32_MAX).valid);
    r.head_dim = 0xFFFFFFF0u;
    require(!fdt::decode_capacity_plan(r, 28).valid);
    r.head_dim = 256;
    r.num_heads = 6;
    r.num_kv_heads = 1;
    require(fdt::decode_capacity_plan(r, fdt::kDecodeMaxSplits).valid);
    require(!fdt::decode_capacity_plan(r, fdt::kDecodeMaxSplits + 1).valid);
    r.splits = fdt::kDecodeMaxSplits + 1;
    require(!fdt::decode_explicit_capacity_plan(r, 28).valid);
    r.splits = 1;
    r.num_heads = 1;
    r.tokens = UINT32_MAX / fdt::kDecodeTilingWords + 1;
    require(!fdt::decode_capacity_plan(r, 28).valid);
    const auto last_range = fdt::decode_balanced_range(UINT32_MAX, 28, 27);
    require(last_range.count > 0 && last_range.begin == UINT32_MAX - last_range.count);
    require(fdt::decode_balanced_range(32, 0, 0).count == 0);
}

inline void run()
{
    check_capacity_plans();
    // The five bounded rungs' own geometries, plus ragged contexts, 4 KV heads, chunked GQA
    // groups, non-power-of-two split counts and the fused/split crossover.
    const Geometry cases[] = {
        {1, 16, 1, 1, 16, 128, 8, 64, 4096},      // rung 1: one tile
        {1, 16, 1, 1, 16, 128, 8, 79, 4096},      // rung 2: two tiles, tail 15
        {1, 16, 1, 1, 16, 128, 8, 257, 4096},     // rung 3: five tiles, tail 1
        {1, 16, 1, 1, 16, 128, 8, 192, 4096},     // rung 4: three tiles = kSlots
        {1, 16, 1, 1, 16, 128, 8, 384, 4096},     // rung 5: six tiles = 2 * kSlots
        {1, 16, 1, 4, 16, 128, 8, 1024, 0},       // four real Split-K workers
        {1, 16, 1, 3, 16, 128, 8, 1000, 0},       // a non-power-of-two split count, ragged
        {1, 16, 1, 5, 16, 128, 8, 641, 0},        // five splits, one-row tail, empty workers
        {4, 16, 1, 1, 16, 128, 8, 300, 4096},     // a batch, ragged
        {2, 64, 4, 2, 16, 128, 16, 1000, 0},      // 4 KV heads, 2 splits
        {2, 64, 4, 2, 6, 128, 16, 1000, 0},       // chunked GQA group: 16 / 6 -> 3 chunks
        {3, 16, 1, 4, 16, 64, 32, 700, 128},      // 64-row pages, fused limit in the middle
        {1, 16, 1, 1, 16, 128, 8, 1, 4096},       // one live row in the whole sequence
    };
    for (const auto& g : cases) { check_dispatch(g); check_descriptors(g); }

    // THE REFUSALS. Each of these is a geometry the device's closed-form cursor cannot express,
    // and each is refused here rather than approximated there.
    std::int32_t length = 1024;
    std::vector<std::uint32_t> image(fdt::decode_tiling_words(1, 1, 1) + 64, 0);
    fdt::DecodeTilingRequest r;
    r.tokens = 1; r.num_heads = 16; r.num_kv_heads = 1; r.splits = 1; r.grid = 1;
    r.max_blocks = 16; r.block_size = 128;
    require(fdt::build_decode_tiling(r, &length, nullptr, image.data()) ==
            fdt::DecodeTilingStatus::kOk);
    // A 192-row page would need an integer division per tile on the SPU.
    r.block_size = 192;
    require(fdt::build_decode_tiling(r, &length, nullptr, image.data()) ==
            fdt::DecodeTilingStatus::kPageSizeNotPow2);
    r.block_size = 128;
    // An unmapped logical page inside a live span cannot be skipped by an affine cursor.
    std::vector<std::int32_t> table(16);
    for (int i = 0; i < 16; ++i) table[std::size_t(i)] = 2 * i + 1;
    require(fdt::build_decode_tiling(r, &length, table.data(), image.data()) ==
            fdt::DecodeTilingStatus::kOk);
    table[3] = -1;  // logical page 3 of 8 live pages
    require(fdt::build_decode_tiling(r, &length, table.data(), image.data()) ==
            fdt::DecodeTilingStatus::kUnmappedPage);
    // Padding PAST the live span is not a hole and must stay admissible.
    table[3] = 7;
    table[9] = -1;
    require(fdt::build_decode_tiling(r, &length, table.data(), image.data()) ==
            fdt::DecodeTilingStatus::kOk);
    // The isolated canary has to name a page and a tile the table and the page size hold.
    r.probe_page = 16;
    require(fdt::build_decode_tiling(r, &length, nullptr, image.data()) ==
            fdt::DecodeTilingStatus::kProbeOutOfRange);
    r.probe_page = 7; r.probe_tile = 2;  // a 128-row page holds tiles 0 and 1
    require(fdt::build_decode_tiling(r, &length, nullptr, image.data()) ==
            fdt::DecodeTilingStatus::kProbeOutOfRange);
    r.probe_tile = 1;
    require(fdt::build_decode_tiling(r, &length, nullptr, image.data()) ==
            fdt::DecodeTilingStatus::kOk);
    {
        const auto* d = reinterpret_cast<const fdt::TurboQuantDecodeTilingData*>(image.data());
        // Page 7 tile 1 is rows 960..1023 of a 1024-row context: a FULL tile, so no tail.
        require(d->num_tiles == 1 && d->block_start_idx == 7 && d->tile_origin == 1 &&
                d->blocks_in_split == 1 && d->tail_rows == 0 && d->regular_tiles == 1);
    }
    // A probe that lands on the sequence's own short tile is probed AS a short tile: without
    // this the one tile worth isolating -- where the tail mask and `lastValid` come into it --
    // is unreachable through this ABI.
    length = 100;  // rows 64..99 of tile 1, so 36 live
    r.probe_page = 0; r.probe_tile = 1;
    require(fdt::build_decode_tiling(r, &length, nullptr, image.data()) ==
            fdt::DecodeTilingStatus::kOk);
    {
        const auto* d = reinterpret_cast<const fdt::TurboQuantDecodeTilingData*>(image.data());
        require(d->num_tiles == 1 && d->tail_rows == 36 && d->regular_tiles == 0 &&
                (d->flags & fdt::kDecodeSplitCarriesTail) != 0u);
    }
    // DIRTY-DATA (N4): a context length outside [0, max_blocks * block_size] is refused, not
    // clamped; the device would otherwise build a tile count from a value the block table cannot
    // cover. 16 pages x 128 rows is this request's hard ceiling.
    length = -1;
    require(fdt::build_decode_tiling(r, &length, nullptr, image.data()) ==
            fdt::DecodeTilingStatus::kContextOutOfRange);
    length = 16 * 128 + 1;
    require(fdt::build_decode_tiling(r, &length, nullptr, image.data()) ==
            fdt::DecodeTilingStatus::kContextOutOfRange);
    length = 1024;
    // And a probe past the live context is refused rather than served as a full tile, so a
    // sweep walking off the end of the grid says so instead of launching over dead rows.
    length = 64;
    require(fdt::build_decode_tiling(r, &length, nullptr, image.data()) ==
            fdt::DecodeTilingStatus::kProbeOutOfRange);
    length = 1024;
    r.probe_page = 7; r.probe_tile = 1;
    // Nothing may be written past the descriptors and the dispatch records.
    for (std::size_t i = fdt::decode_tiling_words(1, 1, 1); i < image.size(); ++i)
        require(image[i] == 0);
}
}  // namespace tiling_gate
