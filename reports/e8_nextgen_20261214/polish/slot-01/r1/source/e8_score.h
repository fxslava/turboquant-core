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
template<class Layout> __simd_vf__ inline void MipsVF(__ubuf__ uint8_t* arena) {
    auto canonical=reinterpret_cast<__ubuf__ float*>(arena+Layout::canonical);auto permutation=reinterpret_cast<__ubuf__ uint32_t*>(arena+Layout::permutation);auto prototypes=reinterpret_cast<__ubuf__ float*>(arena+Layout::prototypes);auto bias=reinterpret_cast<__ubuf__ float*>(arena+Layout::aux+640);auto channels=reinterpret_cast<__ubuf__ uint32_t*>(arena+Layout::channels);uint32_t count=Layout::count;auto mask=R::UpdateMask<float>(count);Values absolute;U parityBits,temporary,eight,zeroBits;R::Duplicate(parityBits,0u);R::Duplicate(eight,8u);R::Duplicate(zeroBits,0u);
    R::LoadAlign(absolute.first,canonical+0*64);R::LoadAlign(temporary,permutation+0*64);R::Xor(parityBits,parityBits,temporary,mask);
    R::LoadAlign(absolute.second,canonical+1*64);R::LoadAlign(temporary,permutation+1*64);R::Xor(parityBits,parityBits,temporary,mask);
    R::LoadAlign(absolute.third,canonical+2*64);R::LoadAlign(temporary,permutation+2*64);R::Xor(parityBits,parityBits,temporary,mask);
    R::LoadAlign(absolute.fourth,canonical+3*64);R::LoadAlign(temporary,permutation+3*64);R::Xor(parityBits,parityBits,temporary,mask);
    R::LoadAlign(absolute.fifth,canonical+4*64);R::LoadAlign(temporary,permutation+4*64);R::Xor(parityBits,parityBits,temporary,mask);
    R::LoadAlign(absolute.sixth,canonical+5*64);R::LoadAlign(temporary,permutation+5*64);R::Xor(parityBits,parityBits,temporary,mask);
    R::LoadAlign(absolute.seventh,canonical+6*64);R::LoadAlign(temporary,permutation+6*64);R::Xor(parityBits,parityBits,temporary,mask);
    R::LoadAlign(absolute.eighth,canonical+7*64);R::LoadAlign(temporary,permutation+7*64);R::Xor(parityBits,parityBits,temporary,mask);
    R::And(parityBits,parityBits,eight,mask);P negativeParity;R::Compare<uint32_t,CMPMODE::NE>(negativeParity,parityBits,zeroBits,mask);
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
    R::StoreAlign(channels+0*64,channelFirst,mask);R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
}

}
