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

__simd_callee__ inline void NormalizeSumMicro(__ubuf__ float* query, __ubuf__ float* norm) {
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
}

__simd_callee__ inline void NormalizeOutputMicro(__ubuf__ float* query, __ubuf__ float* norm,
                                                 __ubuf__ float* soa, __ubuf__ float* sigma) {
    auto all = R::CreateMask<float, R::MaskPattern::ALL>();
    F input, scales, zero, one, safeScale, reciprocals;
    P isZero;
    R::LoadAlign(input, norm);
    SqrtMicro(scales, input, all);
    R::Duplicate(zero, 0.0f);
    R::Duplicate(one, 1.0f);
    R::Compare<float, CMPMODE::EQ>(isZero, scales, zero, all);
    R::Select(scales, one, scales, isZero);
    e8_safe_native::SafePositiveScaleMicro(safeScale, scales, all);
    R::Div<float, &kDivMode>(reciprocals, one, safeScale, all);

    // Each row occupies eight consecutive lanes in the reduction result.
    U lanes, sigmaIndex;
    LanesMicro(lanes);
    R::Muls(sigmaIndex, lanes, 8u, all);
    U last;
    R::Duplicate(last, 63u);
    R::And(sigmaIndex, sigmaIndex, last, all);
    F packed;
    R::Gather(packed, scales, sigmaIndex);
    uint32_t count = 8;
    auto eight = R::UpdateMask<float>(count);
    R::StoreAlign(sigma, packed, eight);

    // Each vector covers eight consecutive queries of eight coordinates.
    U seven, axis, group, destination;
    R::Duplicate(seven, 7u);
    R::And(axis, lanes, seven, all);
    R::Muls(axis, axis, 264u, all);
    R::ShiftRights(group, lanes, static_cast<int16_t>(3), all);
    R::Add(destination, axis, group, all);
    for (uint16_t row = 0; row < 8; ++row) {
        U index;
        F scale, inverse;
        R::Duplicate(index, row * 8u);
        R::Gather(scale, scales, index);
        R::Gather(inverse, reciprocals, index);
        for (uint16_t vector = 0; vector < 4; ++vector) {
            F numerator, refined;
            R::LoadAlign(numerator, query + row * 256 + vector * 64);
            R::Muls(numerator, numerator, 0.0625f, all);
            e8_safe_native::RefinedDivideMicro(refined, numerator, scale, inverse, all);
            R::Scatter(soa + row * 32 + vector * 8, refined, destination, all);
        }
    }
}

__simd_vf__ inline void NormalizeSchedule(__ubuf__ float* query, __ubuf__ float* norm,
                                          __ubuf__ float* soa, __ubuf__ float* sigma) {
    NormalizeSumMicro(query, norm);
    R::LocalMemBar<R::MemType::VEC_STORE, R::MemType::VEC_LOAD>();
    NormalizeOutputMicro(query, norm, soa, sigma);
    R::LocalMemBar<R::MemType::VEC_STORE, R::MemType::VEC_LOAD>();
}
}
