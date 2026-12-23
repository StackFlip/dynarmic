/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

// Half-precision Advanced SIMD arithmetic (FEAT_FP16), computed in binary32.
//
// A binary16 value widens to binary32 exactly. binary32 has more than 2 * 11 + 2 significant bits, so the sum,
// difference, product, quotient or square root of binary16 values, rounded to binary32 and then to binary16 in the
// same direction, is the correctly rounded binary16 result, also when that result is subnormal. Comparisons, minimum
// and maximum are exact. Fused operations are not covered by this and use the FPVectorMulAdd16 opcode instead.
//
// Two things differ from the architecture: FPCR.FZ16 does not flush the inputs, and widening makes a signalling NaN
// quiet, so the *NM operations then prefer the number.

#include "dynarmic/frontend/A64/translate/impl/simd_fp16.h"

#include "dynarmic/common/fp/rounding_mode.h"

namespace Dynarmic::A64 {
namespace {

constexpr size_t half = 16;
constexpr size_t single = 32;

/// The elements of a half-precision vector as binary32 (or 32-bit integers); hi is only used by 128-bit vectors.
struct Wide {
    IR::U128 lo;
    IR::U128 hi;
};

using BinaryFn = IR::U128 (*)(IR::IREmitter&, const IR::U128&, const IR::U128&);

enum class Signedness {
    Signed,
    Unsigned,
};

IR::U128 UpperHalf(TranslatorVisitor& v, const IR::U128& a) {
    return v.ir.VectorRotateWholeVectorRight(a, 64);
}

IR::U128 Join(TranslatorVisitor& v, bool Q, const Wide& narrowed) {
    return Q ? v.ir.VectorInterleaveLower(64, narrowed.lo, narrowed.hi) : narrowed.lo;
}

Wide Widen(TranslatorVisitor& v, bool Q, const IR::U128& a) {
    const auto rounding = v.ir.current_location->FPCR().RMode();
    const IR::U128 lo = v.ir.FPVectorFromHalf(single, a, rounding);
    return {lo, Q ? v.ir.FPVectorFromHalf(single, UpperHalf(v, a), rounding) : lo};
}

IR::U128 NarrowFloat(TranslatorVisitor& v, bool Q, const Wide& a) {
    const auto rounding = v.ir.current_location->FPCR().RMode();
    const IR::U128 lo = v.ir.FPVectorToHalf(single, a.lo, rounding);
    return Join(v, Q, {lo, Q ? v.ir.FPVectorToHalf(single, a.hi, rounding) : lo});
}

IR::U128 NarrowMask(TranslatorVisitor& v, bool Q, const Wide& a) {
    const IR::U128 lo = v.ir.VectorNarrow(single, a.lo);
    return Join(v, Q, {lo, Q ? v.ir.VectorNarrow(single, a.hi) : lo});
}

Wide Apply(TranslatorVisitor& v, bool Q, const Wide& a, const Wide& b, BinaryFn fn) {
    const IR::U128 lo = fn(v.ir, a.lo, b.lo);
    return {lo, Q ? fn(v.ir, a.hi, b.hi) : lo};
}

IR::U128 Add(IR::IREmitter& ir, const IR::U128& a, const IR::U128& b) {
    return ir.FPVectorAdd(single, a, b);
}

IR::U128 Sub(IR::IREmitter& ir, const IR::U128& a, const IR::U128& b) {
    return ir.FPVectorSub(single, a, b);
}

IR::U128 Mul(IR::IREmitter& ir, const IR::U128& a, const IR::U128& b) {
    return ir.FPVectorMul(single, a, b);
}

IR::U128 MulX(IR::IREmitter& ir, const IR::U128& a, const IR::U128& b) {
    return ir.FPVectorMulX(single, a, b);
}

IR::U128 Div(IR::IREmitter& ir, const IR::U128& a, const IR::U128& b) {
    return ir.FPVectorDiv(single, a, b);
}

IR::U128 Max(IR::IREmitter& ir, const IR::U128& a, const IR::U128& b) {
    return ir.FPVectorMax(single, a, b);
}

IR::U128 Min(IR::IREmitter& ir, const IR::U128& a, const IR::U128& b) {
    return ir.FPVectorMin(single, a, b);
}

IR::U128 MaxNumeric(IR::IREmitter& ir, const IR::U128& a, const IR::U128& b) {
    return ir.FPVectorMaxNumeric(single, a, b);
}

IR::U128 MinNumeric(IR::IREmitter& ir, const IR::U128& a, const IR::U128& b) {
    return ir.FPVectorMinNumeric(single, a, b);
}

IR::U128 Greater(IR::IREmitter& ir, const IR::U128& a, const IR::U128& b) {
    return ir.FPVectorGreater(single, a, b);
}

IR::U128 GreaterEqual(IR::IREmitter& ir, const IR::U128& a, const IR::U128& b) {
    return ir.FPVectorGreaterEqual(single, a, b);
}

bool Arithmetic(TranslatorVisitor& v, bool Q, Vec Vm, Vec Vn, Vec Vd, BinaryFn fn) {
    const size_t datasize = Q ? 128 : 64;
    const Wide n = Widen(v, Q, v.V(datasize, Vn));
    const Wide m = Widen(v, Q, v.V(datasize, Vm));
    v.V(datasize, Vd, NarrowFloat(v, Q, Apply(v, Q, n, m, fn)));
    return true;
}

IR::U128 CompareOperands(TranslatorVisitor& v, bool Q, const IR::U128& a, const IR::U128& b, BinaryFn fn) {
    return NarrowMask(v, Q, Apply(v, Q, Widen(v, Q, a), Widen(v, Q, b), fn));
}

bool Compare(TranslatorVisitor& v, bool Q, Vec Vm, Vec Vn, Vec Vd, BinaryFn fn, bool absolute) {
    const size_t datasize = Q ? 128 : 64;
    IR::U128 n = v.V(datasize, Vn);
    IR::U128 m = v.V(datasize, Vm);
    if (absolute) {
        n = v.ir.FPVectorAbs(half, n);
        m = v.ir.FPVectorAbs(half, m);
    }
    v.V(datasize, Vd, CompareOperands(v, Q, n, m, fn));
    return true;
}

/// zero_first compares zero with the operand, which gives the "less" comparisons.
bool CompareZero(TranslatorVisitor& v, bool Q, Vec Vn, Vec Vd, BinaryFn fn, bool zero_first) {
    const size_t datasize = Q ? 128 : 64;
    const IR::U128 n = v.V(datasize, Vn);
    const IR::U128 zero = v.ir.ZeroVector();
    v.V(datasize, Vd, zero_first ? CompareOperands(v, Q, zero, n, fn) : CompareOperands(v, Q, n, zero, fn));
    return true;
}

/// The element of a scalar operation in a vector whose other elements are zero.
IR::U128 ScalarOperand(TranslatorVisitor& v, Vec n) {
    return v.ir.ZeroExtendToQuad(v.V_scalar(half, n));
}

bool ScalarResult(TranslatorVisitor& v, Vec Vd, const IR::U128& result) {
    v.V_scalar(half, Vd, v.ir.VectorGetElement(half, result, 0));
    return true;
}

bool ScalarCompare(TranslatorVisitor& v, Vec Vm, Vec Vn, Vec Vd, BinaryFn fn, bool absolute) {
    IR::U128 n = ScalarOperand(v, Vn);
    IR::U128 m = ScalarOperand(v, Vm);
    if (absolute) {
        n = v.ir.FPVectorAbs(half, n);
        m = v.ir.FPVectorAbs(half, m);
    }
    return ScalarResult(v, Vd, CompareOperands(v, false, n, m, fn));
}

bool ScalarCompareZero(TranslatorVisitor& v, Vec Vn, Vec Vd, BinaryFn fn, bool zero_first) {
    const IR::U128 n = ScalarOperand(v, Vn);
    const IR::U128 zero = v.ir.ZeroVector();
    return ScalarResult(v, Vd, zero_first ? CompareOperands(v, false, zero, n, fn) : CompareOperands(v, false, n, zero, fn));
}

/// fn of the pairs of adjacent elements of a, then of b.
IR::U128 Pairs(TranslatorVisitor& v, const IR::U128& a, const IR::U128& b, BinaryFn fn) {
    return fn(v.ir, v.ir.VectorDeinterleaveEven(single, a, b), v.ir.VectorDeinterleaveOdd(single, a, b));
}

bool Pairwise(TranslatorVisitor& v, bool Q, Vec Vm, Vec Vn, Vec Vd, BinaryFn fn) {
    const size_t datasize = Q ? 128 : 64;
    const Wide n = Widen(v, Q, v.V(datasize, Vn));
    const Wide m = Widen(v, Q, v.V(datasize, Vm));
    const IR::U128 lo = Q ? Pairs(v, n.lo, n.hi, fn) : Pairs(v, n.lo, m.lo, fn);
    v.V(datasize, Vd, NarrowFloat(v, Q, {lo, Q ? Pairs(v, m.lo, m.hi, fn) : lo}));
    return true;
}

bool ScalarPairwise(TranslatorVisitor& v, Vec Vn, Vec Vd, BinaryFn fn) {
    // The two elements next to the pair may hold anything and must not raise an exception.
    const IR::U128 pair = v.ir.ZeroExtendToQuad(v.V_scalar(32, Vn));
    const IR::U128 n = Widen(v, false, pair).lo;
    return ScalarResult(v, Vd, NarrowFloat(v, false, {Pairs(v, n, n, fn), n}));
}

/// The architecture reduces a vector as a tree of adjacent pairs.
bool AcrossLanes(TranslatorVisitor& v, bool Q, Vec Vn, Vec Vd, BinaryFn fn) {
    const Wide n = Widen(v, Q, v.V(Q ? 128 : 64, Vn));
    IR::U128 result = Pairs(v, n.lo, n.hi, fn);
    result = Pairs(v, result, result, fn);
    if (Q) {
        result = Pairs(v, result, result, fn);
    }
    return ScalarResult(v, Vd, NarrowFloat(v, false, {result, result}));
}

IR::U128 FixedToHalf(TranslatorVisitor& v, bool Q, const IR::U128& a, u8 fbits, Signedness sign) {
    const auto rounding = v.ir.current_location->FPCR().RMode();
    const auto convert = [&](const IR::U128& part) -> IR::U128 {
        // A 16-bit integer divided by a power of two is exact in binary32.
        if (sign == Signedness::Signed) {
            return v.ir.FPVectorFromSignedFixed(single, v.ir.VectorSignExtend(half, part), fbits, rounding);
        }
        return v.ir.FPVectorFromUnsignedFixed(single, v.ir.VectorZeroExtend(half, part), fbits, rounding);
    };
    const IR::U128 lo = convert(a);
    return NarrowFloat(v, Q, {lo, Q ? convert(UpperHalf(v, a)) : lo});
}

IR::U128 HalfToFixed(TranslatorVisitor& v, const IR::U128& a, u8 fbits, Signedness sign, FP::RoundingMode rounding) {
    return sign == Signedness::Signed
             ? v.ir.FPVectorToSignedFixed(half, a, fbits, rounding)
             : v.ir.FPVectorToUnsignedFixed(half, a, fbits, rounding);
}

bool IntegerToFloat(TranslatorVisitor& v, bool Q, Vec Vn, Vec Vd, Signedness sign) {
    const size_t datasize = Q ? 128 : 64;
    v.V(datasize, Vd, FixedToHalf(v, Q, v.V(datasize, Vn), 0, sign));
    return true;
}

bool FloatToInteger(TranslatorVisitor& v, bool Q, Vec Vn, Vec Vd, Signedness sign, FP::RoundingMode rounding) {
    const size_t datasize = Q ? 128 : 64;
    v.V(datasize, Vd, HalfToFixed(v, v.V(datasize, Vn), 0, sign, rounding));
    return true;
}

bool ScalarIntegerToFloat(TranslatorVisitor& v, Vec Vn, Vec Vd, Signedness sign) {
    return ScalarResult(v, Vd, FixedToHalf(v, false, ScalarOperand(v, Vn), 0, sign));
}

bool ScalarFloatToInteger(TranslatorVisitor& v, Vec Vn, Vec Vd, Signedness sign, FP::RoundingMode rounding) {
    return ScalarResult(v, Vd, HalfToFixed(v, ScalarOperand(v, Vn), 0, sign, rounding));
}

IR::U128 AbsoluteDifference(TranslatorVisitor& v, bool Q, const IR::U128& a, const IR::U128& b) {
    // The difference is rounded before the sign goes, which matters when rounding towards an infinity.
    const Wide difference = Apply(v, Q, Widen(v, Q, a), Widen(v, Q, b), Sub);
    return v.ir.FPVectorAbs(half, NarrowFloat(v, Q, difference));
}

IR::U128 IndexedElement(TranslatorVisitor& v, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H) {
    const size_t index = concatenate(H, L, M).ZeroExtend();
    return v.ir.VectorBroadcastElement(half, v.V(128, Vmlo.ZeroExtend<Vec>()), index);
}

bool MultiplyByElement(TranslatorVisitor& v, bool Q, const IR::U128& element, Vec Vn, Vec Vd, BinaryFn fn) {
    const size_t datasize = Q ? 128 : 64;
    const Wide n = Widen(v, Q, v.V(datasize, Vn));
    v.V(datasize, Vd, NarrowFloat(v, Q, Apply(v, Q, n, Widen(v, Q, element), fn)));
    return true;
}

bool ScalarMultiply(TranslatorVisitor& v, const IR::U128& m, Vec Vn, Vec Vd, BinaryFn fn) {
    const Wide n = Widen(v, false, ScalarOperand(v, Vn));
    return ScalarResult(v, Vd, NarrowFloat(v, false, Apply(v, false, n, Widen(v, false, m), fn)));
}

/// Folds the bits of a 64-bit integer that binary64 cannot hold into the lowest bit that it can. The result converts
/// to binary64 exactly and lies on the same side of every binary16 value and midpoint as the original.
IR::U64 StickyFor53Bits(TranslatorVisitor& v, const IR::U64& value, Signedness sign) {
    constexpr u64 low_bits = 0x7FF;
    constexpr u8 low_count = 11;
    IR::U64 magnitude = value;
    if (sign == Signedness::Signed) {
        magnitude = v.ir.Eor(value, v.ir.ArithmeticShiftRight(value, v.ir.Imm8(63)));
    }
    // One when a bit is lost at the top (the value needs more than 53 bits), else zero.
    const auto any = [&](const IR::U64& bits) -> IR::U64 {
        return v.ir.LogicalShiftRight(v.ir.Add(bits, v.ir.Imm64(low_bits)), v.ir.Imm8(low_count));
    };
    const IR::U64 is_large = any(v.ir.LogicalShiftRight(magnitude, v.ir.Imm8(53)));
    const IR::U64 mask = v.ir.Sub(v.ir.Imm64(0), is_large);
    const IR::U64 lost = v.ir.And(v.ir.And(value, v.ir.Imm64(low_bits)), mask);
    const IR::U64 sticky = v.ir.LogicalShiftLeft(any(lost), v.ir.Imm8(low_count));
    return v.ir.Or(v.ir.Sub(value, lost), sticky);
}

}  // Anonymous namespace

IR::U16 FixedToHalfScalar(TranslatorVisitor& v, const IR::U32U64& value, size_t fbits, bool is_signed) {
    const auto rounding = v.ir.current_location->FPCR().RMode();
    IR::U32U64 exact = value;
    if (value.GetType() == IR::Type::U64) {
        exact = StickyFor53Bits(v, IR::U64{value}, is_signed ? Signedness::Signed : Signedness::Unsigned);
    }
    const IR::U64 wide = is_signed ? v.ir.FPSignedFixedToDouble(exact, fbits, rounding) : v.ir.FPUnsignedFixedToDouble(exact, fbits, rounding);
    return v.ir.FPDoubleToHalf(wide, rounding);
}

IR::U128 ConvertFixedHalf(TranslatorVisitor& v, bool Q, const IR::U128& operand, u8 fbits, bool is_signed, bool to_float) {
    const Signedness sign = is_signed ? Signedness::Signed : Signedness::Unsigned;
    return to_float ? FixedToHalf(v, Q, operand, fbits, sign) : HalfToFixed(v, operand, fbits, sign, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::FADD_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Arithmetic(*this, Q, Vm, Vn, Vd, Add);
}

bool TranslatorVisitor::FSUB_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Arithmetic(*this, Q, Vm, Vn, Vd, Sub);
}

bool TranslatorVisitor::FMUL_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Arithmetic(*this, Q, Vm, Vn, Vd, Mul);
}

bool TranslatorVisitor::FMULX_vec_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Arithmetic(*this, Q, Vm, Vn, Vd, MulX);
}

bool TranslatorVisitor::FDIV_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Arithmetic(*this, Q, Vm, Vn, Vd, Div);
}

bool TranslatorVisitor::FMAX_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Arithmetic(*this, Q, Vm, Vn, Vd, Max);
}

bool TranslatorVisitor::FMIN_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Arithmetic(*this, Q, Vm, Vn, Vd, Min);
}

bool TranslatorVisitor::FMAXNM_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Arithmetic(*this, Q, Vm, Vn, Vd, MaxNumeric);
}

bool TranslatorVisitor::FMINNM_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Arithmetic(*this, Q, Vm, Vn, Vd, MinNumeric);
}

bool TranslatorVisitor::FADDP_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Pairwise(*this, Q, Vm, Vn, Vd, Add);
}

bool TranslatorVisitor::FADDP_pair_1(Vec Vn, Vec Vd) {
    return ScalarPairwise(*this, Vn, Vd, Add);
}

bool TranslatorVisitor::FMAXP_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Pairwise(*this, Q, Vm, Vn, Vd, Max);
}

bool TranslatorVisitor::FMAXP_pair_1(Vec Vn, Vec Vd) {
    return ScalarPairwise(*this, Vn, Vd, Max);
}

bool TranslatorVisitor::FMINP_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Pairwise(*this, Q, Vm, Vn, Vd, Min);
}

bool TranslatorVisitor::FMINP_pair_1(Vec Vn, Vec Vd) {
    return ScalarPairwise(*this, Vn, Vd, Min);
}

bool TranslatorVisitor::FMAXNMP_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Pairwise(*this, Q, Vm, Vn, Vd, MaxNumeric);
}

bool TranslatorVisitor::FMAXNMP_pair_1(Vec Vn, Vec Vd) {
    return ScalarPairwise(*this, Vn, Vd, MaxNumeric);
}

bool TranslatorVisitor::FMINNMP_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Pairwise(*this, Q, Vm, Vn, Vd, MinNumeric);
}

bool TranslatorVisitor::FMINNMP_pair_1(Vec Vn, Vec Vd) {
    return ScalarPairwise(*this, Vn, Vd, MinNumeric);
}

bool TranslatorVisitor::FMAXV_1(bool Q, Vec Vn, Vec Vd) {
    return AcrossLanes(*this, Q, Vn, Vd, Max);
}

bool TranslatorVisitor::FMINV_1(bool Q, Vec Vn, Vec Vd) {
    return AcrossLanes(*this, Q, Vn, Vd, Min);
}

bool TranslatorVisitor::FMAXNMV_1(bool Q, Vec Vn, Vec Vd) {
    return AcrossLanes(*this, Q, Vn, Vd, MaxNumeric);
}

bool TranslatorVisitor::FMINNMV_1(bool Q, Vec Vn, Vec Vd) {
    return AcrossLanes(*this, Q, Vn, Vd, MinNumeric);
}

bool TranslatorVisitor::FCMGE_reg_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Compare(*this, Q, Vm, Vn, Vd, GreaterEqual, false);
}

bool TranslatorVisitor::FCMGE_reg_1(Vec Vm, Vec Vn, Vec Vd) {
    return ScalarCompare(*this, Vm, Vn, Vd, GreaterEqual, false);
}

bool TranslatorVisitor::FCMGT_reg_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Compare(*this, Q, Vm, Vn, Vd, Greater, false);
}

bool TranslatorVisitor::FCMGT_reg_1(Vec Vm, Vec Vn, Vec Vd) {
    return ScalarCompare(*this, Vm, Vn, Vd, Greater, false);
}

bool TranslatorVisitor::FACGE_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Compare(*this, Q, Vm, Vn, Vd, GreaterEqual, true);
}

bool TranslatorVisitor::FACGE_1(Vec Vm, Vec Vn, Vec Vd) {
    return ScalarCompare(*this, Vm, Vn, Vd, GreaterEqual, true);
}

bool TranslatorVisitor::FACGT_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return Compare(*this, Q, Vm, Vn, Vd, Greater, true);
}

bool TranslatorVisitor::FACGT_1(Vec Vm, Vec Vn, Vec Vd) {
    return ScalarCompare(*this, Vm, Vn, Vd, Greater, true);
}

bool TranslatorVisitor::FCMGE_zero_3(bool Q, Vec Vn, Vec Vd) {
    return CompareZero(*this, Q, Vn, Vd, GreaterEqual, false);
}

bool TranslatorVisitor::FCMGE_zero_1(Vec Vn, Vec Vd) {
    return ScalarCompareZero(*this, Vn, Vd, GreaterEqual, false);
}

bool TranslatorVisitor::FCMGT_zero_3(bool Q, Vec Vn, Vec Vd) {
    return CompareZero(*this, Q, Vn, Vd, Greater, false);
}

bool TranslatorVisitor::FCMGT_zero_1(Vec Vn, Vec Vd) {
    return ScalarCompareZero(*this, Vn, Vd, Greater, false);
}

bool TranslatorVisitor::FCMLE_3(bool Q, Vec Vn, Vec Vd) {
    return CompareZero(*this, Q, Vn, Vd, GreaterEqual, true);
}

bool TranslatorVisitor::FCMLE_1(Vec Vn, Vec Vd) {
    return ScalarCompareZero(*this, Vn, Vd, GreaterEqual, true);
}

bool TranslatorVisitor::FCMLT_3(bool Q, Vec Vn, Vec Vd) {
    return CompareZero(*this, Q, Vn, Vd, Greater, true);
}

bool TranslatorVisitor::FCMLT_1(Vec Vn, Vec Vd) {
    return ScalarCompareZero(*this, Vn, Vd, Greater, true);
}

bool TranslatorVisitor::FCVTNS_3(bool Q, Vec Vn, Vec Vd) {
    return FloatToInteger(*this, Q, Vn, Vd, Signedness::Signed, FP::RoundingMode::ToNearest_TieEven);
}

bool TranslatorVisitor::FCVTNS_1(Vec Vn, Vec Vd) {
    return ScalarFloatToInteger(*this, Vn, Vd, Signedness::Signed, FP::RoundingMode::ToNearest_TieEven);
}

bool TranslatorVisitor::FCVTNU_3(bool Q, Vec Vn, Vec Vd) {
    return FloatToInteger(*this, Q, Vn, Vd, Signedness::Unsigned, FP::RoundingMode::ToNearest_TieEven);
}

bool TranslatorVisitor::FCVTNU_1(Vec Vn, Vec Vd) {
    return ScalarFloatToInteger(*this, Vn, Vd, Signedness::Unsigned, FP::RoundingMode::ToNearest_TieEven);
}

bool TranslatorVisitor::FCVTMS_3(bool Q, Vec Vn, Vec Vd) {
    return FloatToInteger(*this, Q, Vn, Vd, Signedness::Signed, FP::RoundingMode::TowardsMinusInfinity);
}

bool TranslatorVisitor::FCVTMS_1(Vec Vn, Vec Vd) {
    return ScalarFloatToInteger(*this, Vn, Vd, Signedness::Signed, FP::RoundingMode::TowardsMinusInfinity);
}

bool TranslatorVisitor::FCVTMU_3(bool Q, Vec Vn, Vec Vd) {
    return FloatToInteger(*this, Q, Vn, Vd, Signedness::Unsigned, FP::RoundingMode::TowardsMinusInfinity);
}

bool TranslatorVisitor::FCVTMU_1(Vec Vn, Vec Vd) {
    return ScalarFloatToInteger(*this, Vn, Vd, Signedness::Unsigned, FP::RoundingMode::TowardsMinusInfinity);
}

bool TranslatorVisitor::FCVTAS_3(bool Q, Vec Vn, Vec Vd) {
    return FloatToInteger(*this, Q, Vn, Vd, Signedness::Signed, FP::RoundingMode::ToNearest_TieAwayFromZero);
}

bool TranslatorVisitor::FCVTAS_1(Vec Vn, Vec Vd) {
    return ScalarFloatToInteger(*this, Vn, Vd, Signedness::Signed, FP::RoundingMode::ToNearest_TieAwayFromZero);
}

bool TranslatorVisitor::FCVTAU_3(bool Q, Vec Vn, Vec Vd) {
    return FloatToInteger(*this, Q, Vn, Vd, Signedness::Unsigned, FP::RoundingMode::ToNearest_TieAwayFromZero);
}

bool TranslatorVisitor::FCVTAU_1(Vec Vn, Vec Vd) {
    return ScalarFloatToInteger(*this, Vn, Vd, Signedness::Unsigned, FP::RoundingMode::ToNearest_TieAwayFromZero);
}

bool TranslatorVisitor::FCVTPS_3(bool Q, Vec Vn, Vec Vd) {
    return FloatToInteger(*this, Q, Vn, Vd, Signedness::Signed, FP::RoundingMode::TowardsPlusInfinity);
}

bool TranslatorVisitor::FCVTPS_1(Vec Vn, Vec Vd) {
    return ScalarFloatToInteger(*this, Vn, Vd, Signedness::Signed, FP::RoundingMode::TowardsPlusInfinity);
}

bool TranslatorVisitor::FCVTPU_3(bool Q, Vec Vn, Vec Vd) {
    return FloatToInteger(*this, Q, Vn, Vd, Signedness::Unsigned, FP::RoundingMode::TowardsPlusInfinity);
}

bool TranslatorVisitor::FCVTPU_1(Vec Vn, Vec Vd) {
    return ScalarFloatToInteger(*this, Vn, Vd, Signedness::Unsigned, FP::RoundingMode::TowardsPlusInfinity);
}

bool TranslatorVisitor::FCVTZS_int_3(bool Q, Vec Vn, Vec Vd) {
    return FloatToInteger(*this, Q, Vn, Vd, Signedness::Signed, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::FCVTZS_int_1(Vec Vn, Vec Vd) {
    return ScalarFloatToInteger(*this, Vn, Vd, Signedness::Signed, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::FCVTZU_int_3(bool Q, Vec Vn, Vec Vd) {
    return FloatToInteger(*this, Q, Vn, Vd, Signedness::Unsigned, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::FCVTZU_int_1(Vec Vn, Vec Vd) {
    return ScalarFloatToInteger(*this, Vn, Vd, Signedness::Unsigned, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::SCVTF_int_3(bool Q, Vec Vn, Vec Vd) {
    return IntegerToFloat(*this, Q, Vn, Vd, Signedness::Signed);
}

bool TranslatorVisitor::SCVTF_int_1(Vec Vn, Vec Vd) {
    return ScalarIntegerToFloat(*this, Vn, Vd, Signedness::Signed);
}

bool TranslatorVisitor::UCVTF_int_3(bool Q, Vec Vn, Vec Vd) {
    return IntegerToFloat(*this, Q, Vn, Vd, Signedness::Unsigned);
}

bool TranslatorVisitor::UCVTF_int_1(Vec Vn, Vec Vd) {
    return ScalarIntegerToFloat(*this, Vn, Vd, Signedness::Unsigned);
}

bool TranslatorVisitor::FMUL_elt_3(bool Q, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return MultiplyByElement(*this, Q, IndexedElement(*this, L, M, Vmlo, H), Vn, Vd, Mul);
}

bool TranslatorVisitor::FMUL_elt_1(Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return ScalarMultiply(*this, IndexedElement(*this, L, M, Vmlo, H), Vn, Vd, Mul);
}

bool TranslatorVisitor::FMULX_elt_3(bool Q, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return MultiplyByElement(*this, Q, IndexedElement(*this, L, M, Vmlo, H), Vn, Vd, MulX);
}

bool TranslatorVisitor::FMULX_elt_1(Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return ScalarMultiply(*this, IndexedElement(*this, L, M, Vmlo, H), Vn, Vd, MulX);
}

bool TranslatorVisitor::FMULX_vec_1(Vec Vm, Vec Vn, Vec Vd) {
    return ScalarMultiply(*this, ScalarOperand(*this, Vm), Vn, Vd, MulX);
}

bool TranslatorVisitor::FABD_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    const size_t datasize = Q ? 128 : 64;
    V(datasize, Vd, AbsoluteDifference(*this, Q, V(datasize, Vn), V(datasize, Vm)));
    return true;
}

bool TranslatorVisitor::FABD_1(Vec Vm, Vec Vn, Vec Vd) {
    return ScalarResult(*this, Vd, AbsoluteDifference(*this, false, ScalarOperand(*this, Vn), ScalarOperand(*this, Vm)));
}

bool TranslatorVisitor::FSQRT_1(bool Q, Vec Vn, Vec Vd) {
    const size_t datasize = Q ? 128 : 64;
    const Wide n = Widen(*this, Q, V(datasize, Vn));
    const IR::U128 lo = ir.FPVectorSqrt(single, n.lo);
    V(datasize, Vd, NarrowFloat(*this, Q, {lo, Q ? ir.FPVectorSqrt(single, n.hi) : lo}));
    return true;
}

}  // namespace Dynarmic::A64
