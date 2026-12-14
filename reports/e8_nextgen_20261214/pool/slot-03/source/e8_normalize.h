#pragma once
#include "kernel_operator.h"
#include "e8_wave5_vector_layout.h"
#include "e8_safe_native.h"
namespace e8_producer {
using namespace AscendC;
namespace R = AscendC::Reg;
using F = R::RegTensor<float>;
using U = R::RegTensor<uint32_t>;
using I = R::RegTensor<int32_t>;
using P = R::MaskReg;
constexpr unsigned kNorm = e8::kNorm;
constexpr unsigned kTemporary = e8::kReciprocal;
constexpr unsigned kStatus = e8::kStatus;
static constexpr R::CastTrait kNumericCast = {R::RegLayout::UNKNOWN, R::SatMode::NO_SAT, R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr R::SqrtSpecificMode kSqrtMode = {R::MaskMergeMode::ZEROING, false, SqrtAlgo::PRECISION_0ULP_FTZ_FALSE};
static constexpr R::DivSpecificMode kDivMode = {R::MaskMergeMode::ZEROING, false, DivAlgo::PRECISION_0ULP_FTZ_FALSE};
static constexpr R::CastTrait kHalfCast = {R::RegLayout::ZERO, R::SatMode::NO_SAT, R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
__simd_callee__ inline void LanesMicro(U& lanes) {
    auto& signedLanes = reinterpret_cast<I&>(lanes);
    R::Arange(signedLanes, int32_t(0));
}

__simd_callee__ inline void SqrtMicro(F& dst,F& src,P& mask) {
    F zero,one,safe,result;P positive;R::Duplicate(zero,0.0f);R::Duplicate(one,1.0f);
    R::Compare<float,CMPMODE::GT>(positive,src,zero,mask);R::Select(safe,src,one,positive);
    R::Sqrt<float,&kSqrtMode>(result,safe,mask);R::Select(dst,result,zero,positive);
}

__simd_callee__ inline void BroadcastFirst(F& destination,F& source) { U zeros;R::Duplicate(zeros,0u);R::Gather(destination,source,zeros); }

__simd_vf__ inline void NormalizeSumSchedule(__ubuf__ float* query, __ubuf__ float* norm) {
    auto all = R::CreateMask<float, R::MaskPattern::ALL>();
    uint32_t sixteenCount = 16;
    uint32_t eightCount = 8;
    auto sixteen = R::UpdateMask<float>(sixteenCount);
    auto eight = R::UpdateMask<float>(eightCount);
    R::RegTensor<uint32_t> axis, halfIndex, sourceIndex;
    LanesMicro(axis);
    R::Duplicate(halfIndex, 0u);
    R::RegTensor<uint32_t> seven, halfOffset;
    R::Duplicate(seven, 7u);
    R::And(sourceIndex, axis, seven, all);
    R::ShiftRights(halfIndex, axis, static_cast<int16_t>(3), all);
    R::Muls(halfOffset, halfIndex, 128u, all);
    R::Add(sourceIndex, sourceIndex, halfOffset, all);
    for (uint16_t row = 0; row < 8; ++row) {
        R::RegTensor<float> accumulator, values, reduced, scale;
        R::Duplicate(accumulator, 0.0f);
        for (uint16_t chunk = 0; chunk < 16; ++chunk) {
            R::Gather(values, query + row * 256 + chunk * 8, sourceIndex, sixteen);
            R::Muls(values, values, 0.0625f, sixteen);
            R::Mul(values, values, values, sixteen);
            R::Add(accumulator, accumulator, values, sixteen);
        }
        R::PairReduceElem<R::PairReduce::SUM>(reduced, accumulator, sixteen);
        uint32_t count = 8;
        auto mask = R::UpdateMask<float>(count);
        R::PairReduceElem<R::PairReduce::SUM>(accumulator, reduced, mask);
        count = 4;
        mask = R::UpdateMask<float>(count);
        R::PairReduceElem<R::PairReduce::SUM>(reduced, accumulator, mask);
        count = 2;
        mask = R::UpdateMask<float>(count);
        R::PairReduceElem<R::PairReduce::SUM>(accumulator, reduced, mask);
        BroadcastFirst(scale, accumulator);
        R::Muls(scale, scale, 0.00390625f, all);
        R::StoreAlign(norm + row * 8, scale, eight);
    }
    R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
}

__simd_vf__ inline void NormalizeScaleSchedule(__ubuf__ float* norm,__ubuf__ uint8_t* arena) {
    auto all=R::CreateMask<float,R::MaskPattern::ALL>();
    F input,scale,zero,one;P isZero;
    R::LoadAlign(input,norm);SqrtMicro(scale,input,all);
    R::Duplicate(zero,0.0f);R::Duplicate(one,1.0f);
    R::Compare<float,CMPMODE::EQ>(isZero,scale,zero,all);R::Select(scale,one,scale,isZero);
    R::LocalMemBar<R::MemType::VEC_LOAD,R::MemType::VEC_STORE>();
    R::StoreAlign(norm,scale,all);
    F reciprocal,safeScale;e8_safe_native::SafePositiveScaleMicro(safeScale,scale,all);
    R::Div<float,&kDivMode>(reciprocal,one,safeScale,all);
    R::StoreAlign(reinterpret_cast<__ubuf__ float*>(arena+kTemporary),reciprocal,all);
    U ready;R::Duplicate(ready,1u);uint32_t firstCount=1;auto first=R::UpdateMask<uint32_t>(firstCount);
    R::StoreAlign(reinterpret_cast<__ubuf__ uint32_t*>(arena+kStatus),ready,first);
    R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
}

__simd_vf__ inline void NormalizeDivideSchedule(__ubuf__ float* query,__ubuf__ float* norm,__ubuf__ float* reciprocal,uint32_t row,uint32_t vector) {
    auto all=R::CreateMask<float,R::MaskPattern::ALL>();
    R::LocalMemBar<R::MemType::VEC_LOAD,R::MemType::VEC_STORE>();
    F scale,inverse,numerator,refined;
    R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(scale,norm+row*8);
    R::LoadAlign<float,R::LoadDist::DIST_BRC_B32>(inverse,reciprocal+row*8);
    R::LoadAlign(numerator,query+row*256+vector*64);
    R::Muls(numerator,numerator,0.0625f,all);
    e8_safe_native::RefinedDivideMicro(refined,numerator,scale,inverse,all);
    R::StoreAlign(query+row*256+vector*64,refined,all);
    R::LocalMemBar<R::MemType::VEC_STORE,R::MemType::VEC_LOAD>();
}

}
