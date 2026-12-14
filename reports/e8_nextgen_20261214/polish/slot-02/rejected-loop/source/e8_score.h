#pragma once
#include "e8_codec.h"
namespace e8_fullorbit {
template<unsigned channel,unsigned compact> __simd_callee__ __attribute__((always_inline)) inline void ScoreMicro(__ubuf__ float* prototypes,__ubuf__ float* bias,Values& absolute,P& negativeParity,F& bestFirst,U& channelFirst,P& mask) {
        F score;
        {
            F termFirst;{ F weight;R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(weight,prototypes+0*72+channel);R::Mul(termFirst,absolute.first,weight,mask); }
            F termSecond;{ F weight;R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(weight,prototypes+1*72+channel);R::Mul(termSecond,absolute.second,weight,mask); }
            F termThird;{ F weight;R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(weight,prototypes+2*72+channel);R::Mul(termThird,absolute.third,weight,mask); }
            F termFourth;{ F weight;R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(weight,prototypes+3*72+channel);R::Mul(termFourth,absolute.fourth,weight,mask); }
            F termFifth;{ F weight;R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(weight,prototypes+4*72+channel);R::Mul(termFifth,absolute.fifth,weight,mask); }
            F termSixth;{ F weight;R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(weight,prototypes+5*72+channel);R::Mul(termSixth,absolute.sixth,weight,mask); }
            F termSeventh;{ F weight;R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(weight,prototypes+6*72+channel);R::Mul(termSeventh,absolute.seventh,weight,mask); }
            F termEighth;{ F weight;R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(weight,prototypes+7*72+channel);R::Mul(termEighth,absolute.eighth,weight,mask); }
            F lowerFirst,lowerSecond,upperFirst,upperSecond,lower,upper,corrected,correction,weight,offset;
            R::Add(lowerFirst,termFirst,termSecond,mask);R::Add(lowerSecond,termThird,termFourth,mask);R::Add(upperFirst,termFifth,termSixth,mask);R::Add(upperSecond,termSeventh,termEighth,mask);R::Add(lower,lowerFirst,lowerSecond,mask);R::Add(upper,upperFirst,upperSecond,mask);R::Add(score,lower,upper,mask);
            R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(weight,prototypes+7*72+channel);R::Muls(weight,weight,2.0f,mask);R::Mul(correction,absolute.eighth,weight,mask);R::Sub(corrected,score,correction,mask);R::Select(score,corrected,score,negativeParity);R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(offset,bias+compact);R::Add(score,score,offset,mask);
        }
        F distance;U candidateChannel;R::Muls(distance,score,-1.0f,mask);R::Duplicate(candidateChannel,compact);
        InsertMicro(distance,candidateChannel,bestFirst,channelFirst,mask);
}
template<class Layout> __simd_callee__ __attribute__((always_inline)) inline void MipsMicro(
    __ubuf__ uint8_t* arena,Values& absolute,P& negativeParity,P& mask) {
    auto prototypes=reinterpret_cast<__ubuf__ float*>(arena+Layout::prototypes);
    auto bias=reinterpret_cast<__ubuf__ float*>(arena+Layout::aux+640);
    auto channels=reinterpret_cast<__ubuf__ uint32_t*>(arena+Layout::channels);
    F bestFirst;U channelFirst;R::Duplicate(bestFirst,3.402823466e38f);R::Duplicate(channelFirst,0u);
    ScoreMicro<0,0>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<2,1>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<4,2>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<6,3>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<8,4>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<10,5>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<12,6>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<14,7>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<16,8>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<18,9>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<20,10>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<22,11>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<24,12>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<26,13>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<27,14>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<28,15>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<30,16>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<32,17>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<34,18>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    ScoreMicro<36,19>(prototypes,bias,absolute,negativeParity,bestFirst,channelFirst,mask);
    R::StoreAlign(channels+0*64,channelFirst,mask);
}

template<class Layout> __simd_vf__ inline void EncodeScheduleVF(__ubuf__ uint8_t* arena) {
    #pragma clang loop unroll(disable)
    for (uint32_t batch=0;batch<4;++batch) {
        uint32_t count=Layout::count;
        auto mask=R::UpdateMask<float>(count);
        Values absolute;
        P negativeParity;
        CanonicalMicro<Layout>(arena,batch*64,absolute,negativeParity,mask);
        MipsMicro<Layout>(arena,absolute,negativeParity,mask);
        R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
        RestoreMicro<Layout>(arena);
        R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
        LookupMicro<Layout>(arena,batch*64);
        R::LocalMemBar<R::MemType::VEC_LOAD,R::MemType::VEC_STORE>();
    }
    R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
}
}
