#pragma once
#include "e8_codec.h"

namespace e8_fullorbit {
// Eight 64-query planes to 64 rows of eight contiguous FP32. Interleave
// distant axes first, then successively halve their separation.
template<class L> __simd_vf__ inline void PackVF(__ubuf__ uint8_t* mem) {
    auto u=reinterpret_cast<__ubuf__ float*>(mem+L::canonical);
    auto packed=reinterpret_cast<__ubuf__ float*>(mem+L::packed);
    auto top=reinterpret_cast<__ubuf__ float*>(mem+L::top2);
    auto perm=reinterpret_cast<__ubuf__ uint32_t*>(mem+L::permutation);
    auto mask=R::CreateMask<uint32_t,R::MaskPattern::ALL>();
    U parity,t,eight,zero;
    R::Duplicate(parity,0u);
    R::Duplicate(eight,8u);
    R::Duplicate(zero,0u);
    #pragma clang loop unroll(full)
    for (unsigned i=0;i<8;i++) {
        R::LoadAlign(t,perm+64*i);
        R::Xor(parity,parity,t,mask);
    }
    R::And(parity,parity,eight,mask);
    P negative;
    R::Compare<uint32_t,CMPMODE::NE>(negative,parity,zero,mask);
    F a0,a1,a2,a3,a4,a5,a6,a7;
    R::LoadAlign(a0,u+0*64);
    R::LoadAlign(a1,u+1*64);
    R::LoadAlign(a2,u+2*64);
    R::LoadAlign(a3,u+3*64);
    R::LoadAlign(a4,u+4*64);
    R::LoadAlign(a5,u+5*64);
    R::LoadAlign(a6,u+6*64);
    R::LoadAlign(a7,u+7*64);
    F negated;
    R::Muls(negated,a7,-1.0f,mask);
    R::Select(a7,negated,a7,negative);
    R::StoreAlign(top,a0,mask);
    R::StoreAlign(top+64,a1,mask);
    F b0,b1,b2,b3,b4,b5,b6,b7;
    R::Interleave(b0,b4,a0,a4);
    R::Interleave(b1,b5,a1,a5);
    R::Interleave(b2,b6,a2,a6);
    R::Interleave(b3,b7,a3,a7);
    F c0,c1,c2,c3,c4,c5,c6,c7;
    R::Interleave(c0,c2,b0,b2);
    R::Interleave(c1,c3,b1,b3);
    R::Interleave(c4,c6,b4,b6);
    R::Interleave(c5,c7,b5,b7);
    F d0,d1,d2,d3,d4,d5,d6,d7;
    R::Interleave(d0,d1,c0,c1);
    R::Interleave(d2,d3,c2,c3);
    R::Interleave(d4,d5,c4,c5);
    R::Interleave(d6,d7,c6,c7);
    R::StoreAlign(packed+0*64,d0,mask);
    R::StoreAlign(packed+1*64,d1,mask);
    R::StoreAlign(packed+2*64,d2,mask);
    R::StoreAlign(packed+3*64,d3,mask);
    R::StoreAlign(packed+4*64,d4,mask);
    R::StoreAlign(packed+5*64,d5,mask);
    R::StoreAlign(packed+6*64,d6,mask);
    R::StoreAlign(packed+7*64,d7,mask);
    R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
}

template<unsigned Index> __simd_callee__ __attribute__((always_inline)) inline void UpdateMicro(
    F& best,U& winner,F& dot,__ubuf__ float* bias,P& mask) {
    F offset,score;
    R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(offset,bias+Index);
    R::Add(score,dot,offset,mask);
    if constexpr(Index==0) {
        best=score;
        R::Duplicate(winner,0u);
    } else {
        P better;
        U candidate;
        R::Compare<float,CMPMODE::GT>(better,score,best,mask);
        R::Duplicate(candidate,Index);
        R::Select(best,score,best,better);
        R::Select(winner,candidate,winner,better);
    }
}
template<unsigned Index,unsigned Pair> __simd_callee__ __attribute__((always_inline)) inline void DirectMicro(
    F& best,U& winner,F& top0,F& top1,__ubuf__ float* direct,__ubuf__ float* bias,P& mask) {
    F w0,w1,d0,d1,dot;
    R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(w0,direct+2*Pair);
    R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(w1,direct+2*Pair+1);
    R::Mul(d0,top0,w0,mask);
    R::Mul(d1,top1,w1,mask);
    R::Add(dot,d0,d1,mask);
    UpdateMicro<Index>(best,winner,dot,bias,mask);
}

// Sixteen contiguous loads, four register stages. Each final register
// contains one projected column in lane-local order.
template<class L> __simd_vf__ inline void SelectVF(__ubuf__ uint8_t* mem) {
    auto p=reinterpret_cast<__ubuf__ float*>(mem+L::landing);
    auto top=reinterpret_cast<__ubuf__ float*>(mem+L::top2);
    auto bias=reinterpret_cast<__ubuf__ float*>(mem+L::aux+640);
    auto direct=reinterpret_cast<__ubuf__ float*>(mem+L::aux+832);
    auto channels=reinterpret_cast<__ubuf__ uint32_t*>(mem+L::channels);
    auto mask=R::CreateMask<uint32_t,R::MaskPattern::ALL>();
    F a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15;
    R::LoadAlign(a0,p+0*64);
    R::LoadAlign(a1,p+1*64);
    R::LoadAlign(a2,p+2*64);
    R::LoadAlign(a3,p+3*64);
    R::LoadAlign(a4,p+4*64);
    R::LoadAlign(a5,p+5*64);
    R::LoadAlign(a6,p+6*64);
    R::LoadAlign(a7,p+7*64);
    R::LoadAlign(a8,p+8*64);
    R::LoadAlign(a9,p+9*64);
    R::LoadAlign(a10,p+10*64);
    R::LoadAlign(a11,p+11*64);
    R::LoadAlign(a12,p+12*64);
    R::LoadAlign(a13,p+13*64);
    R::LoadAlign(a14,p+14*64);
    R::LoadAlign(a15,p+15*64);
    F b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15;
    R::DeInterleave(b0,b1,a0,a1);
    R::DeInterleave(b2,b3,a2,a3);
    R::DeInterleave(b4,b5,a4,a5);
    R::DeInterleave(b6,b7,a6,a7);
    R::DeInterleave(b8,b9,a8,a9);
    R::DeInterleave(b10,b11,a10,a11);
    R::DeInterleave(b12,b13,a12,a13);
    R::DeInterleave(b14,b15,a14,a15);
    F c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11,c12,c13,c14,c15;
    R::DeInterleave(c0,c2,b0,b2);
    R::DeInterleave(c1,c3,b1,b3);
    R::DeInterleave(c4,c6,b4,b6);
    R::DeInterleave(c5,c7,b5,b7);
    R::DeInterleave(c8,c10,b8,b10);
    R::DeInterleave(c9,c11,b9,b11);
    R::DeInterleave(c12,c14,b12,b14);
    R::DeInterleave(c13,c15,b13,b15);
    F d0,d1,d2,d3,d4,d5,d6,d7,d8,d9,d10,d11,d12,d13,d14,d15;
    R::DeInterleave(d0,d4,c0,c4);
    R::DeInterleave(d1,d5,c1,c5);
    R::DeInterleave(d2,d6,c2,c6);
    R::DeInterleave(d3,d7,c3,c7);
    R::DeInterleave(d8,d12,c8,c12);
    R::DeInterleave(d9,d13,c9,c13);
    R::DeInterleave(d10,d14,c10,c14);
    R::DeInterleave(d11,d15,c11,c15);
    F e0,e1,e2,e3,e4,e5,e6,e7,e8,e9,e10,e11,e12,e13,e14,e15;
    R::DeInterleave(e0,e8,d0,d8);
    R::DeInterleave(e1,e9,d1,d9);
    R::DeInterleave(e2,e10,d2,d10);
    R::DeInterleave(e3,e11,d3,d11);
    R::DeInterleave(e4,e12,d4,d12);
    R::DeInterleave(e5,e13,d5,d13);
    R::DeInterleave(e6,e14,d6,d14);
    R::DeInterleave(e7,e15,d7,d15);
    F top0,top1,best;
    U winner;
    R::LoadAlign(top0,top);
    R::LoadAlign(top1,top+64);
    DirectMicro<0,0>(best,winner,top0,top1,direct,bias,mask); // ID 0
    DirectMicro<1,1>(best,winner,top0,top1,direct,bias,mask); // ID 2
    UpdateMicro<2>(best,winner,e0,bias,mask); // ID 4
    DirectMicro<3,2>(best,winner,top0,top1,direct,bias,mask); // ID 6
    UpdateMicro<4>(best,winner,e1,bias,mask); // ID 8
    UpdateMicro<5>(best,winner,e2,bias,mask); // ID 10
    UpdateMicro<6>(best,winner,e3,bias,mask); // ID 12
    UpdateMicro<7>(best,winner,e4,bias,mask); // ID 14
    UpdateMicro<8>(best,winner,e5,bias,mask); // ID 16
    DirectMicro<9,3>(best,winner,top0,top1,direct,bias,mask); // ID 18
    UpdateMicro<10>(best,winner,e6,bias,mask); // ID 20
    UpdateMicro<11>(best,winner,e7,bias,mask); // ID 22
    UpdateMicro<12>(best,winner,e8,bias,mask); // ID 24
    UpdateMicro<13>(best,winner,e9,bias,mask); // ID 26
    UpdateMicro<14>(best,winner,e10,bias,mask); // ID 27
    UpdateMicro<15>(best,winner,e11,bias,mask); // ID 28
    UpdateMicro<16>(best,winner,e12,bias,mask); // ID 30
    UpdateMicro<17>(best,winner,e13,bias,mask); // ID 32
    UpdateMicro<18>(best,winner,e14,bias,mask); // ID 34
    UpdateMicro<19>(best,winner,e15,bias,mask); // ID 36
    R::StoreAlign(channels,winner,mask);
    R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
}
}
