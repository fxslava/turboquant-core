#pragma once
#include "kernel_operator.h"
namespace e8_safe_native {
namespace R = AscendC::Reg;
using F = R::RegTensor<float>;
using U = R::RegTensor<uint32_t>;
using P = R::MaskReg;
__simd_callee__ inline void FiniteMaskMicro(P& finite, F& value, P& mask) {
    U absoluteMask, absoluteBits, infinity;
    auto& bits = reinterpret_cast<U&>(value);
    R::Duplicate(absoluteMask, 0x7fffffffu);
    R::Duplicate(infinity, 0x7f800000u);
    R::And(absoluteBits, bits, absoluteMask, mask);
    R::Compare<uint32_t, AscendC::CMPMODE::LT>(finite, absoluteBits, infinity, mask);
}
__simd_callee__ inline void PositiveFiniteMaskMicro(P& valid, F& value, P& mask) {
    U zero, infinity;
    P positive;
    auto& bits = reinterpret_cast<U&>(value);
    R::Duplicate(zero, 0u);
    R::Duplicate(infinity, 0x7f800000u);
    R::Compare<uint32_t, AscendC::CMPMODE::LT>(valid, bits, infinity, mask);
    R::Compare<uint32_t, AscendC::CMPMODE::GT>(positive, bits, zero, mask);
    R::And(valid, valid, positive, mask);
}
__simd_callee__ inline void SafePositiveScaleMicro(F& safe, F& scale, P& mask) {
    P valid;
    F one;
    PositiveFiniteMaskMicro(valid, scale, mask);
    R::Duplicate(one, 1.0f);
    R::Select(safe, scale, one, valid);
}
__simd_callee__ inline void SafeFiniteInputMicro(F& safe, F& value, P& mask) {
    P finite;
    F zero;
    FiniteMaskMicro(finite, value, mask);
    R::Duplicate(zero, 0.0f);
    R::Select(safe, value, zero, finite);
}
__simd_callee__ inline void RestoreQuotientMicro(F& result, F& refined, F& numerator, F& scale, P& mask) {
    U absoluteMask, signMask, infinity, nanBits, zero, numeratorAbsolute, scaleAbsolute, signs, signedInfinity;
    auto& numeratorBits = reinterpret_cast<U&>(numerator);
    auto& scaleBits = reinterpret_cast<U&>(scale);
    P numeratorFinite, scaleValid, active, scaleInfinite, choose, numeratorInfinite, scaleZero, numeratorNonzero, numeratorNotNan;
    R::Duplicate(absoluteMask, 0x7fffffffu);
    R::Duplicate(signMask, 0x80000000u);
    R::Duplicate(infinity, 0x7f800000u);
    R::Duplicate(nanBits, 0x7fc00000u);
    R::Duplicate(zero, 0u);
    R::And(numeratorAbsolute, numeratorBits, absoluteMask, mask);
    R::And(scaleAbsolute, scaleBits, absoluteMask, mask);
    R::Xor(signs, numeratorBits, scaleBits, mask);
    R::And(signs, signs, signMask, mask);
    R::Or(signedInfinity, signs, infinity, mask);
    R::Compare<uint32_t, AscendC::CMPMODE::LT>(numeratorFinite, numeratorAbsolute, infinity, mask);
    PositiveFiniteMaskMicro(scaleValid, scale, mask);
    R::And(active, numeratorFinite, scaleValid, mask);
    auto& quietNan = reinterpret_cast<F&>(nanBits);
    R::Select(result, refined, quietNan, active);
    R::Compare<uint32_t, AscendC::CMPMODE::EQ>(scaleInfinite, scaleAbsolute, infinity, mask);
    R::And(choose, scaleInfinite, numeratorFinite, mask);
    auto& signedZero = reinterpret_cast<F&>(signs);
    R::Select(result, signedZero, result, choose);
    R::Compare<uint32_t, AscendC::CMPMODE::EQ>(numeratorInfinite, numeratorAbsolute, infinity, mask);
    R::And(choose, numeratorInfinite, scaleValid, mask);
    auto& exceptionalInfinity = reinterpret_cast<F&>(signedInfinity);
    R::Select(result, exceptionalInfinity, result, choose);
    R::Compare<uint32_t, AscendC::CMPMODE::EQ>(scaleZero, scaleAbsolute, zero, mask);
    R::Compare<uint32_t, AscendC::CMPMODE::GT>(numeratorNonzero, numeratorAbsolute, zero, mask);
    R::Compare<uint32_t, AscendC::CMPMODE::LE>(numeratorNotNan, numeratorAbsolute, infinity, mask);
    R::And(choose, scaleZero, numeratorNonzero, mask);
    R::And(choose, choose, numeratorNotNan, mask);
    R::Select(result, exceptionalInfinity, result, choose);
}
__simd_callee__ inline void RefinedDivideMicro(F& result, F& numerator, F& scale, F& reciprocal, P& mask) {
    P numeratorFinite, scaleValid, active, zeroResult;
    F zero, one, safeNumerator, safeScale, safeReciprocal, negativeScale, product, residual, refined;
    FiniteMaskMicro(numeratorFinite, numerator, mask);
    PositiveFiniteMaskMicro(scaleValid, scale, mask);
    R::And(active, numeratorFinite, scaleValid, mask);
    R::Duplicate(zero, 0.0f);
    R::Duplicate(one, 1.0f);
    R::Select(safeNumerator, numerator, zero, active);
    R::Select(safeScale, scale, one, active);
    R::Select(safeReciprocal, reciprocal, one, active);
    R::Mul(product, safeNumerator, safeReciprocal, mask);
    R::Muls(negativeScale, safeScale, -1.0f, mask);
    residual = safeNumerator;
    R::MulAddDst<float>(residual, negativeScale, product, mask);
    refined = product;
    R::MulAddDst<float>(refined, safeReciprocal, residual, mask);
    R::Compare<float, AscendC::CMPMODE::EQ>(zeroResult, refined, zero, mask);
    U signMask, signs;
    auto& numeratorBits = reinterpret_cast<U&>(numerator);
    R::Duplicate(signMask, 0x80000000u);
    R::And(signs, numeratorBits, signMask, mask);
    auto& signedZero = reinterpret_cast<F&>(signs);
    R::Select(refined, signedZero, refined, zeroResult);
    RestoreQuotientMicro(result, refined, numerator, scale, mask);
}
__simd_callee__ inline void ReconstructionMultiplyMicro(F& product, F& coordinate, F& scale, P& mask) {
    F one, safeScale, originalCoordinate;
    originalCoordinate = coordinate;
    P finite;
    FiniteMaskMicro(finite, scale, mask);
    R::Duplicate(one, 1.0f);
    R::Select(safeScale, scale, one, finite);
    R::Mul(product, originalCoordinate, safeScale, mask);
    U absoluteMask, signMask, infinity, nanBits, zero, scaleAbsolute, coordinateAbsolute, signs, signedInfinity;
    auto& scaleBits = reinterpret_cast<U&>(scale);
    auto& coordinateBits = reinterpret_cast<U&>(originalCoordinate);
    R::Duplicate(absoluteMask, 0x7fffffffu);
    R::Duplicate(signMask, 0x80000000u);
    R::Duplicate(infinity, 0x7f800000u);
    R::Duplicate(nanBits, 0x7fc00000u);
    R::Duplicate(zero, 0u);
    R::And(scaleAbsolute, scaleBits, absoluteMask, mask);
    R::And(coordinateAbsolute, coordinateBits, absoluteMask, mask);
    auto& quietNan = reinterpret_cast<F&>(nanBits);
    R::Select(product, product, quietNan, finite);
    P scaleInfinite, coordinateNonzero, choose;
    R::Compare<uint32_t, AscendC::CMPMODE::EQ>(scaleInfinite, scaleAbsolute, infinity, mask);
    R::Compare<uint32_t, AscendC::CMPMODE::GT>(coordinateNonzero, coordinateAbsolute, zero, mask);
    R::And(choose, scaleInfinite, coordinateNonzero, mask);
    R::Xor(signs, coordinateBits, scaleBits, mask);
    R::And(signs, signs, signMask, mask);
    R::Or(signedInfinity, signs, infinity, mask);
    auto& exceptionalInfinity = reinterpret_cast<F&>(signedInfinity);
    R::Select(product, exceptionalInfinity, product, choose);
}
}
