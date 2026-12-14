"""Exercise the runner's placement and mask code with host memory in place of ACL."""
from pathlib import Path
import subprocess
source = Path("e8_fullorbit_runner_rot_hybrid.cpp").read_text()
cpp = """
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdio>
void require(bool ok,const std::string& msg) { if (!ok) throw std::runtime_error(msg); }
struct GuardedBuffer {
    unsigned guard=512,active=139264;
    std::string name="cache";
    std::vector<uint8_t> expected=std::vector<uint8_t>(active+2*guard,0x5a),bytes=expected;
    uint8_t* host(){return bytes.data()+guard;}
    void* payload(){return host();}
""" + source[source.index("    void assertInactive"):source.index("float value(")] + """
int main() {
    std::array<uint32_t,19> meta{};
    auto build=[&]{return Placement(reinterpret_cast<const uint8_t*>(meta.data()),meta[18]);};
    unsigned tests=0;
    for(unsigned mode:{0u,1u}) for(unsigned region=0;region<8;++region)
    for(unsigned start=0;start<32;++start) for(unsigned n=1;n<=8;++n) {
        meta[16]=region;meta[17]=mode;meta[18]=n;
        if(!mode && start%8+2*n>8)continue;
        GuardedBuffer b;
        std::vector<uint8_t> labels(n*1024),sigma(n*64);
        unsigned first=region*17408;
        for(unsigned i=0;i<2*n;++i){
            unsigned chunk=mode?(start+13*i)%32:start+i;
            meta[i]=chunk*8;
            unsigned packet=first+chunk/8*4352;
            std::memset(b.host()+packet+512*(chunk%8),1+i,512);
            std::memset(b.host()+packet+4096+32*(chunk%8),33+i,32);
        }
        auto p=build();
        assert(p.address(b,p.labelOffset[0])==b.host()+first+(mode?0:start/8*4352+start%8*512));
        assert(p.address(b,p.sigmaOffset[0])==b.host()+first+(mode?0:start/8*4352+4096+start%8*32));
        p.gather(b,n,labels,sigma);
        for(unsigned i=0;i<labels.size();++i)assert(labels[i]==1+i/512);
        for(unsigned i=0;i<sigma.size();++i)assert(sigma[i]==33+i/32);
        ++tests;
    }
    auto reject=[&]{try{build();}catch(const std::runtime_error&){return;}assert(false);};
    meta[18]=1;meta[0]=meta[1]=0;reject();
    meta[1]=1;reject();meta[1]=256;reject();
    meta[17]=0;meta[0]=56;meta[1]=64;reject();
    meta[0]=0;meta[1]=16;reject();
    meta[1]=8;meta[17]=2;reject();
    meta[17]=1;meta[16]=8;reject();
    meta[16]=0;
    GuardedBuffer b;
    std::vector<uint8_t> labels(1024),sigma(64);
    b.host()[139263]=0;
    try{build().gather(b,1,labels,sigma);assert(false);}catch(const std::runtime_error&){}
    printf("PASS %u valid plans, 7 rejected plans, inactive byte mutation detected. Host memory only.\\n",tests);
}
"""
Path("placement_test.cc").write_text(cpp)
subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","placement_test.cc","-o","placement_test"],check=True)
subprocess.run(["./placement_test"],check=True)
