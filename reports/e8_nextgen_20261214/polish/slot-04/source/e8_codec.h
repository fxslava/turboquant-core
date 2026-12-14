#pragma once
#include "kernel_operator.h"
namespace e8_fullorbit {
using namespace AscendC;
namespace R = AscendC::Reg;
using F = R::RegTensor<float>;
using U = R::RegTensor<uint32_t>;
using I = R::RegTensor<int32_t>;
using P = R::MaskReg;
struct Values { F first, second, third, fourth, fifth, sixth, seventh, eighth; };
struct Indices { U first, second, third, fourth, fifth, sixth, seventh, eighth; };
struct Signs { I first, second, third, fourth, fifth, sixth, seventh, eighth; };
static constexpr R::CastTrait kNumericCast = {R::RegLayout::UNKNOWN,R::SatMode::NO_SAT,R::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
__simd_callee__ __attribute__((always_inline)) inline void ExchangeMicro(F& left,F& right,U& leftAxis,U& rightAxis,P& mask) {
    F oldLeft;
    U oldAxis;
    P exchange;
    R::Compare<float,CMPMODE::GT>(exchange,right,left,mask);
    oldLeft=left;oldAxis=leftAxis;R::Select(left,right,left,exchange);R::Select(right,oldLeft,right,exchange);R::Select(leftAxis,rightAxis,leftAxis,exchange);R::Select(rightAxis,oldAxis,rightAxis,exchange);
}
__simd_callee__ __attribute__((always_inline)) inline void InsertMicro(F& value,U& channel,F& best,U& bestChannel,P& mask) {
    F previous;U previousChannel;P wins;R::Compare<float,CMPMODE::LT>(wins,value,best,mask);previous=best;previousChannel=bestChannel;R::Select(best,value,best,wins);R::Select(bestChannel,channel,bestChannel,wins);R::Select(value,previous,value,wins);R::Select(channel,previousChannel,channel,wins);
}
template<unsigned Axis> __simd_callee__ __attribute__((always_inline)) inline void LoadAxisMicro(
    __ubuf__ float* query,F& magnitude,U& entry,P& mask) {
    F value,zero;
    U positiveCode,negativeCode;
    P negative;
    R::LoadAlign(value,query+Axis*264);
    R::Abs(magnitude,value,mask);
    R::Duplicate(zero,0.0f);
    R::Compare<float,CMPMODE::LT>(negative,value,zero,mask);
    R::Duplicate(positiveCode,Axis);
    R::Duplicate(negativeCode,Axis+8u);
    R::Select(entry,negativeCode,positiveCode,negative);
}

template<class Layout> __simd_callee__ __attribute__((always_inline)) inline void CanonicalMicro(
    __ubuf__ uint8_t* arena,uint32_t firstQuery,Values& sorted,P& mask) {
    auto query=reinterpret_cast<__ubuf__ float*>(arena+Layout::query)+firstQuery;
    auto permutation=reinterpret_cast<__ubuf__ uint32_t*>(arena+Layout::permutation);
    Indices order;
    LoadAxisMicro<0>(query,sorted.first,order.first,mask);
    LoadAxisMicro<1>(query,sorted.second,order.second,mask);
    LoadAxisMicro<2>(query,sorted.third,order.third,mask);
    LoadAxisMicro<3>(query,sorted.fourth,order.fourth,mask);
    LoadAxisMicro<4>(query,sorted.fifth,order.fifth,mask);
    LoadAxisMicro<5>(query,sorted.sixth,order.sixth,mask);
    LoadAxisMicro<6>(query,sorted.seventh,order.seventh,mask);
    LoadAxisMicro<7>(query,sorted.eighth,order.eighth,mask);

    // Odd-even transposition. Every comparison is adjacent and strict,
    // so equal magnitudes retain their original axis order.
    #pragma clang loop unroll(full)
    for (unsigned pair=0;pair<4;++pair) {
        ExchangeMicro(sorted.first,sorted.second,order.first,order.second,mask);
        ExchangeMicro(sorted.third,sorted.fourth,order.third,order.fourth,mask);
        ExchangeMicro(sorted.fifth,sorted.sixth,order.fifth,order.sixth,mask);
        ExchangeMicro(sorted.seventh,sorted.eighth,order.seventh,order.eighth,mask);
        ExchangeMicro(sorted.second,sorted.third,order.second,order.third,mask);
        ExchangeMicro(sorted.fourth,sorted.fifth,order.fourth,order.fifth,mask);
        ExchangeMicro(sorted.sixth,sorted.seventh,order.sixth,order.seventh,mask);
    }
    R::StoreAlign(permutation+0*64,order.first,mask);
    R::StoreAlign(permutation+1*64,order.second,mask);
    R::StoreAlign(permutation+2*64,order.third,mask);
    R::StoreAlign(permutation+3*64,order.fourth,mask);
    R::StoreAlign(permutation+4*64,order.fifth,mask);
    R::StoreAlign(permutation+5*64,order.sixth,mask);
    R::StoreAlign(permutation+6*64,order.seventh,mask);
    R::StoreAlign(permutation+7*64,order.eighth,mask);

}

template<class Layout> __simd_vf__ inline void CanonicalVF(__ubuf__ uint8_t* arena,uint32_t firstQuery) {
    auto canonical=reinterpret_cast<__ubuf__ float*>(arena+Layout::canonical);
    uint32_t count=Layout::count;
    auto mask=R::UpdateMask<float>(count);
    Values sorted;
    CanonicalMicro<Layout>(arena,firstQuery,sorted,mask);
    R::StoreAlign(canonical+0*64,sorted.first,mask);
    R::StoreAlign(canonical+1*64,sorted.second,mask);
    R::StoreAlign(canonical+2*64,sorted.third,mask);
    R::StoreAlign(canonical+3*64,sorted.fourth,mask);
    R::StoreAlign(canonical+4*64,sorted.fifth,mask);
    R::StoreAlign(canonical+5*64,sorted.sixth,mask);
    R::StoreAlign(canonical+6*64,sorted.seventh,mask);
    R::StoreAlign(canonical+7*64,sorted.eighth,mask);
    R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
}

template<unsigned Axis> __simd_callee__ __attribute__((always_inline)) inline void RestoreAxisMicro(
    __ubuf__ int32_t* coordinates,__ubuf__ int32_t* prototypes,__ubuf__ uint32_t* permutation,
    U& channels,U& lanes,I& parity,P& mask) {
    U entry,axis,signBit,index;I sign,coordinate;
    R::LoadAlign(entry,permutation+Axis*64);
    U seven;R::Duplicate(seven,7u);R::And(axis,entry,seven,mask);
    R::ShiftRights(signBit,entry,static_cast<int16_t>(3),mask);
    R::Muls(sign,reinterpret_cast<I&>(signBit),-2,mask);R::Adds(sign,sign,1,mask);
    U q2index; R::Adds(q2index,channels,Axis*20u,mask);
    R::Gather(coordinate,prototypes,q2index,mask);

    if constexpr(Axis==7) {
        I prototypeSign;R::ShiftRights(prototypeSign,coordinate,static_cast<int16_t>(31),mask);
        R::Muls(prototypeSign,prototypeSign,2,mask);R::Adds(prototypeSign,prototypeSign,1,mask);
        R::Abs(coordinate,coordinate,mask);R::Mul(coordinate,coordinate,prototypeSign,mask);
        R::Mul(coordinate,coordinate,parity,mask);
    } else R::Abs(coordinate,coordinate,mask);
    R::Mul(coordinate,coordinate,sign,mask);
    R::Muls(index,axis,64u,mask);R::Add(index,index,lanes,mask);
    R::Scatter(coordinates,coordinate,index,mask);
}

template<class Layout> __simd_callee__ __attribute__((always_inline)) inline void RestoreMicro(__ubuf__ uint8_t* arena) {
    auto permutation=reinterpret_cast<__ubuf__ uint32_t*>(arena+Layout::permutation);
    auto prototypes=reinterpret_cast<__ubuf__ int32_t*>(arena+Layout::aux);
    auto coordinates=reinterpret_cast<__ubuf__ int32_t*>(arena+Layout::coordinates);
    auto selected=reinterpret_cast<__ubuf__ uint32_t*>(arena+Layout::channels);
    uint32_t count=64;auto mask=R::UpdateMask<float>(count);
    U parityBits,temporary,eight;R::Duplicate(parityBits,0u);R::Duplicate(eight,8u);
    #pragma clang loop unroll(full)
    for (unsigned axis=0;axis<8;++axis) {R::LoadAlign(temporary,permutation+axis*64);R::Xor(parityBits,parityBits,temporary,mask);}
    R::And(parityBits,parityBits,eight,mask);R::ShiftRights(parityBits,parityBits,static_cast<int16_t>(3),mask);
    I parity;R::Muls(parity,reinterpret_cast<I&>(parityBits),-2,mask);R::Adds(parity,parity,1,mask);
    I signedLane;R::Arange(signedLane,0);auto& lanes=reinterpret_cast<U&>(signedLane);U channels;R::LoadAlign(channels,selected);
    RestoreAxisMicro<0>(coordinates,prototypes,permutation,channels,lanes,parity,mask);
    RestoreAxisMicro<1>(coordinates,prototypes,permutation,channels,lanes,parity,mask);
    RestoreAxisMicro<2>(coordinates,prototypes,permutation,channels,lanes,parity,mask);
    RestoreAxisMicro<3>(coordinates,prototypes,permutation,channels,lanes,parity,mask);
    RestoreAxisMicro<4>(coordinates,prototypes,permutation,channels,lanes,parity,mask);
    RestoreAxisMicro<5>(coordinates,prototypes,permutation,channels,lanes,parity,mask);
    RestoreAxisMicro<6>(coordinates,prototypes,permutation,channels,lanes,parity,mask);
    RestoreAxisMicro<7>(coordinates,prototypes,permutation,channels,lanes,parity,mask);
}


template<unsigned Axis> __simd_callee__ __attribute__((always_inline)) inline void KeyMicro(__ubuf__ int32_t* coordinates,U& key,U& nz,U& sign,U& odd,P& mask) {
    I v,magnitude;
    U zero,one,scale,bits,digit,scaled;
    P nonzero,negative;
    R::LoadAlign(v,coordinates+Axis*64);
    R::Abs(magnitude,v,mask);
    auto& mag=reinterpret_cast<U&>(magnitude);
    R::Duplicate(zero,0u);
    R::Duplicate(one,1u);
    R::Duplicate(scale,1u<<Axis);
    if constexpr(Axis==0) R::And(odd,mag,one,mask);
    R::ShiftRights(digit,mag,static_cast<int16_t>(1),mask);
    R::Muls(scaled,digit,1u<<(2*Axis),mask);
    R::Add(key,key,scaled,mask);
    R::Compare<uint32_t,CMPMODE::NE>(nonzero,mag,zero,mask);
    R::Select(bits,scale,zero,nonzero);
    R::Add(nz,nz,bits,mask);
    I izero; R::Duplicate(izero,0);
    R::Compare<int32_t,CMPMODE::LT>(negative,v,izero,mask);
    R::Select(bits,scale,zero,negative);
    if constexpr(Axis==7) {
        P suppress;
        R::Compare<uint32_t,CMPMODE::NE>(suppress,odd,zero,mask);
        R::Select(bits,zero,bits,suppress);
    }
    R::Add(sign,sign,bits,mask);
}

template<class Layout> __simd_callee__ __attribute__((always_inline)) inline void LookupMicro(__ubuf__ uint8_t* arena,uint32_t firstQuery) {
    auto coords=reinterpret_cast<__ubuf__ int32_t*>(arena+Layout::coordinates);
    auto offsets=reinterpret_cast<__ubuf__ uint32_t*>(arena+Layout::aux+1024);
    auto base=offsets+512;
    auto nib=base+2304;
    auto output=reinterpret_cast<__ubuf__ uint16_t*>(arena+Layout::labels);
    auto mask=R::CreateMask<uint32_t,R::MaskPattern::ALL>();
    U key,nz,sign,odd;
    R::Duplicate(key,0u); R::Duplicate(nz,0u); R::Duplicate(sign,0u);
    KeyMicro<0>(coords,key,nz,sign,odd,mask);
    KeyMicro<1>(coords,key,nz,sign,odd,mask);
    KeyMicro<2>(coords,key,nz,sign,odd,mask);
    KeyMicro<3>(coords,key,nz,sign,odd,mask);
    KeyMicro<4>(coords,key,nz,sign,odd,mask);
    KeyMicro<5>(coords,key,nz,sign,odd,mask);
    KeyMicro<6>(coords,key,nz,sign,odd,mask);
    KeyMicro<7>(coords,key,nz,sign,odd,mask);

    U row,lo,nzLo,nzHi,sgLo,sgHi,temp,disp,idx,origin,left,right,packedLeft,packedRight;
    U scale,result,fifteen,byte,high;
    R::Duplicate(fifteen,15u); R::Duplicate(byte,255u); R::Duplicate(high,240u);
    R::ShiftRights(row,key,static_cast<int16_t>(8),mask);
    R::Muls(temp,odd,256u,mask); R::Add(row,row,temp,mask);
    R::Gather(disp,offsets,row,mask);
    R::And(lo,key,byte,mask); R::Add(idx,disp,lo,mask);
    R::Gather(origin,base,idx,mask);
    R::And(nzLo,nz,fifteen,mask); R::And(sgLo,sign,fifteen,mask);
    R::Muls(temp,nzLo,16u,mask); R::Add(idx,temp,sgLo,mask);
    R::Gather(left,nib,idx,mask);
    R::And(nzHi,nz,high,mask); R::ShiftRights(sgHi,sign,static_cast<int16_t>(4),mask);
    R::Add(idx,nzHi,sgHi,mask); R::Gather(right,nib,idx,mask);
    R::And(packedLeft,left,fifteen,mask);
    R::And(packedRight,right,fifteen,mask);
    R::ShiftRights(scale,left,static_cast<int16_t>(4),mask);
    R::Mul(temp,scale,packedRight,mask);
    R::Add(result,origin,packedLeft,mask); R::Add(result,result,temp,mask);
    R::RegTensor<uint16_t> packed; P packedMask;
    R::Pack<uint16_t,uint32_t>(packed,result);
    R::Pack<R::HighLowPart::LOWEST>(packedMask,mask);
    R::StoreAlign(output+firstQuery,packed,packedMask);
}

template<class Layout> __simd_vf__ inline void RestoreLookupVF(__ubuf__ uint8_t* arena,uint32_t firstQuery) {
    RestoreMicro<Layout>(arena);
    R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
    LookupMicro<Layout>(arena,firstQuery);
    R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
}
}
