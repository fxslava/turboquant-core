#include "tests/common/camodel_session.hpp"
#include "tests/common/turboquant_production.hpp"

using namespace tq_production;
using camodel::GuardedDeviceBuffer;

int main() try {
    camodel::Session session(2);
    constexpr unsigned rows = 3, heads = 6;
    GuardedDeviceBuffer k(4352), v(4352), offsets(64), query(16*256*4), result(heads*256*2);
    for (unsigned plane=0; plane<2; ++plane) {
        auto& dst = plane ? v : k;
        auto* bytes = static_cast<unsigned char*>(dst.host_payload());
        std::memset(bytes, 0xff, 4352);
        for (unsigned row=0; row<rows; ++row) {
            float scale = row_scale(row,0,plane);
            std::memcpy(bytes+4096+4*row,&scale,4);
            for (unsigned g=0; g<32; ++g) {
                uint16_t label = e8_label(row,0,plane,g);
                std::memcpy(bytes+row*64+2*g,&label,2);
            }
        }
        dst.upload();
    }
    std::memset(offsets.host_payload(),0,64);
    offsets.upload();
    std::vector<float> q(16*256);
    for (unsigned h=0; h<heads; ++h) q[h*256+query_channel(0,h)] = query_value(0,h);
    std::memcpy(query.host_payload(),q.data(),query.payload_bytes);
    query.upload();
    e8_decode::Launch c{1,rows,kAttentionScale,1,1,1,1,false,2};
    e8_decode::Buffers b{k.payload(),v.payload(),offsets.payload(),query.payload(),result.payload(),
                          nullptr,nullptr,nullptr};
    launch_e8_fused_decode_fp32(session.stream,&c,&b);
    camodel::check(aclrtSynchronizeStream(session.stream),"legacy drain");
    result.download();
    std::vector<uint16_t> out(heads*256);
    std::memcpy(out.data(),result.host_payload(),result.payload_bytes);
    const Plan plan({"raw",1,rows,1,heads,1,false},64);
    auto m = metrics(out,attention_reference(plan,Mode::e8,false));
    print_accuracy(m);
    require(m.relative_l2<.003 && m.cosine>=.99999,"legacy raw mismatch");
    std::puts(" PASS legacy raw");
#ifdef CHECK_STATS
    GuardedDeviceBuffer tasks(128), slices(2*result.payload_bytes), stats(2*heads*64);
    e8_decode::Task descriptors[]{{0,0,0,1,rows,0,0},{4,0,0,0,0,0,0}};
    std::memcpy(tasks.host_payload(),descriptors,sizeof(descriptors));
    tasks.upload();
    c.splits=2;
    c.single_pass=true;
    b.tasks=tasks.payload();
    b.output=slices.payload();
    launch_e8_fused_decode_stats(session.stream,&c,&b,stats.payload());
    camodel::check(aclrtSynchronizeStream(session.stream),"single_pass drain");
    stats.download();
    slices.download();
    stats.assert_guards();
    slices.assert_guards();
    tasks.download();
    tasks.assert_guards();
    require(!std::memcmp(slices.host_payload(),out.data(),result.payload_bytes),"live slice mismatch");
    for (auto& x : out) x=0;
    require(!std::memcmp(static_cast<uint8_t*>(slices.host_payload())+result.payload_bytes,
                         out.data(),result.payload_bytes),"empty slice mismatch");
    std::array<float,2*heads*16> pairs;
    std::memcpy(pairs.data(),stats.host_payload(),sizeof(pairs));
    for (unsigned h=0; h<heads; ++h) {
        double maximum=-1e30, mass=0;
        for (unsigned row=0; row<rows; ++row) {
            std::array<float,256> key;
            reconstruct(Mode::e8,row,0,0,key.data());
            double score=double(key[query_channel(0,h)])*query_value(0,h)*kAttentionScale;
            maximum=std::max(maximum,score);
            mass+=std::exp(score);
        }
        require(std::abs(pairs[h*16]-maximum)<1e-5 &&
                std::abs(pairs[h*16+8]-mass*std::exp(-maximum))<2e-5,"live stats");
        require(pairs[(h+heads)*16]==-std::numeric_limits<float>::max() &&
                pairs[(h+heads)*16+8]==0,"empty stats");
    }
    std::puts("PASS single_pass two independent split records");
#endif
    for (auto* p : {&k,&v,&offsets,&query,&result}) {
        p->download();
        p->assert_guards();
    }
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
