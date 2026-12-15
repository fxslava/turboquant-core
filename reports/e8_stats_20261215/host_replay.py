"""Compile the actual SIMT address calculations with serial loads/stores on Linux."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
src = (root / "src/turboquant/decode/e8/e8_serving.cpp").read_text()
body = src[src.index("__simt_vf__"):src.index("inline void Scatter(")]
body = body[:body.rindex("__simt_vf__")]
prelude = r"""
#include "src/turboquant/common/e8_serving.hpp"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>
#define __simt_vf__
#define __launch_bounds__(n)
#define __gm__
namespace e8_serving {
struct { unsigned x; } threadIdx;
constexpr unsigned kThreads = 256;
template<class T> T ReadGlobal(const T* p) { return *p; }
template<class T> void asc_stcg(T* p, T x) { *p = x; }
void asc_threadfence() {}
"""
driver = r"""
}
using namespace e8_serving;
int main() {
    unsigned cases = 0;
    for (unsigned ratio : {1u, 5u, 6u, 7u, 12u, 13u})
    for (unsigned splits : {1u, 2u, 4u})
    for (unsigned len = 0; len <= 129; ++len) {
        const unsigned heads = ratio * 2, count = heads * 2;
        DecodeLaunch c{2, heads, 2, 64, 12, 3, splits, 28, .0625f};
        const auto l = scratch_layout(c);
        auto* scratch = static_cast<unsigned char*>(std::aligned_alloc(32, stats_scratch_bytes(l)));
        assert(scratch);
        std::memset(scratch, 0xff, stats_scratch_bytes(l));
        int lengths[]{int(len), 129 - int(len)}, pages[]{9, 1, 7, 0, 11, 3};
        std::vector<float> q(count * 256);
        for (unsigned i=0; i<q.size(); ++i) q[i] = i+1;
        const unsigned grid = 4*splits;
        for (unsigned b=0; b<grid; ++b)
            for (threadIdx.x=0; threadIdx.x<256; ++threadIdx.x)
                Prepare(q.data(), pages, lengths, scratch, 2, heads, 2, 64, 12, 3, splits,
                        l.offset_stride, l.groups, l.offsets, l.query, b, grid);
        auto* tasks = reinterpret_cast<e8_decode::Task*>(scratch);
        auto* offsets = reinterpret_cast<uint64_t*>(scratch+l.offsets);
        for (unsigned i=0; i<grid; ++i) {
            unsigned lane=i/splits;
            auto range=e8_decode::split_range(lengths[lane/2],64,splits,i%splits);
            assert(tasks[i].lane==lane && tasks[i].tiles==range.tiles && tasks[i].last_rows==range.last_rows);
            assert(tasks[i].offsets_index==i*l.offset_stride);
            for (unsigned t=0; t<l.offset_stride; ++t) {
                unsigned expected=t<range.tiles ? (pages[3*(lane/2)+range.first_tile+t]*2+lane%2)*4352 : 0;
                assert(offsets[i*l.offset_stride+t]==expected);
            }
        }
        auto* padded = reinterpret_cast<uint16_t*>(scratch+l.output);
        auto* records = reinterpret_cast<float*>(scratch+l.bytes);
        auto* query = reinterpret_cast<float*>(scratch+l.query);
        for (unsigned lane=0; lane<4; ++lane)
            for (unsigned g=0; g<l.groups; ++g)
                for (unsigned h=0; h<16; ++h) {
                    const unsigned job=lane*l.groups+g, logical=lane*ratio+6*g+h, ph=job*6+h;
                    const bool live=h<6 && g*6+h<ratio;
                    for (unsigned k=0; k<256; ++k) {
                        assert(query[(job*16+h)*256+k]==(live?q[logical*256+k]:0));
                        if (live) padded[ph*256+k]=logical*256+k;
                    }
                    if (live) { records[ph*16]=logical+1; records[ph*16+8]=-float(logical+1); }
                }
        for (bool enabled : {false,true}) {
            std::vector<float> stats(2*count, 0);
            std::vector<uint16_t> out(count*256, 65535);
            for (unsigned b=0; b<grid; ++b)
                for (threadIdx.x=0; threadIdx.x<256; ++threadIdx.x)
                    Gather(padded,out.data(),enabled?records:nullptr,enabled?stats.data():nullptr,
                           2,heads,2,l.groups,b,grid);
            for (unsigned i=0; i<out.size(); ++i) assert(out[i]==i);
            for (unsigned i=0; i<count; ++i) {
                assert(stats[2*i]==(enabled?i+1:0));
                assert(stats[2*i+1]==(enabled?-float(i+1):0));
            }
            ++cases;
        }
        std::free(scratch);
    }
    std::printf("PASS %u serial Prepare/Gather cases\n",cases);
}
"""
with tempfile.TemporaryDirectory() as temp:
    exe = Path(temp) / "replay"
    subprocess.run(["g++", "-std=c++17", "-O2", "-I", str(root), "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all", "-no-pie", "-x", "c++", "-", "-o", str(exe)],
                   input=prelude + body + driver, text=True, check=True)
    subprocess.run([exe], check=True)
