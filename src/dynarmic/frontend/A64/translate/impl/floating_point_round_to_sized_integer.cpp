/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

// FRINT32Z, FRINT32X, FRINT64Z and FRINT64X (FEAT_FRINTTS), and FJCVTZS (FEAT_JSCVT).

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {
namespace {

/// -2^31 or -2^63, and the same without the sign, in the format of an element.
struct Limits {
    u64 lowest;
    u64 above_highest;
};

Limits GetLimits(size_t esize, size_t intsize) {
    const u64 exponent = intsize - 1;
    if (esize == 32) {
        const u64 power = (exponent + 127) << 23;
        return {power | 0x80000000, power};
    }
    const u64 power = (exponent + 1023) << 52;
    return {power | 0x8000000000000000, power};
}

/// FPRoundIntN() of the architecture for each element. A NaN, an infinity and a value that rounds to an integer out of
/// range all give the lowest integer and the invalid exception, and never the inexact one.
IR::U128 RoundToSizedInteger(TranslatorVisitor& v, size_t esize, size_t intsize, const IR::U128& operand, FP::RoundingMode rounding_mode) {
    const Limits limits = GetLimits(esize, intsize);
    const IR::U128 lowest = v.ir.VectorBroadcast(esize, v.I(esize, limits.lowest));
    const IR::U128 above_highest = v.ir.VectorBroadcast(esize, v.I(esize, limits.above_highest));

    const IR::U128 rounded = v.ir.FPVectorRoundInt(esize, operand, rounding_mode, false);
    const IR::U128 in_range = v.ir.VectorAnd(v.ir.FPVectorGreaterEqual(esize, rounded, lowest), v.ir.FPVectorGreater(esize, above_highest, rounded));
    // An element of ones is a NaN, for which this comparison raises the invalid exception.
    v.ir.FPVectorGreater(esize, v.ir.VectorNot(in_range), v.ir.ZeroVector());
    // Elements out of range are zero here, which is exact.
    const IR::U128 result = v.ir.FPVectorRoundInt(esize, v.ir.VectorAnd(operand, in_range), rounding_mode, true);
    return v.ir.VectorOr(result, v.ir.VectorAndNot(lowest, in_range));
}

bool ScalarOperation(TranslatorVisitor& v, Imm<2> type, size_t intsize, Vec Vn, Vec Vd, FP::RoundingMode rounding_mode) {
    if (type != 0b00 && type != 0b01) {
        return v.UnallocatedEncoding();
    }
    const size_t esize = type == 0b00 ? 32 : 64;
    const IR::U128 operand = v.ir.ZeroExtendToQuad(v.V_scalar(esize, Vn));
    const IR::U128 result = RoundToSizedInteger(v, esize, intsize, operand, rounding_mode);
    v.V_scalar(esize, Vd, v.ir.VectorGetElement(esize, result, 0));
    return true;
}

bool VectorOperation(TranslatorVisitor& v, bool Q, bool sz, size_t intsize, Vec Vn, Vec Vd, FP::RoundingMode rounding_mode) {
    if (sz && !Q) {
        return v.ReservedValue();
    }
    const size_t datasize = Q ? 128 : 64;
    v.V(datasize, Vd, RoundToSizedInteger(v, sz ? 64 : 32, intsize, v.V(datasize, Vn), rounding_mode));
    return true;
}

}  // namespace

bool TranslatorVisitor::FRINT32Z_float(Imm<2> type, Vec Vn, Vec Vd) {
    return ScalarOperation(*this, type, 32, Vn, Vd, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::FRINT32X_float(Imm<2> type, Vec Vn, Vec Vd) {
    return ScalarOperation(*this, type, 32, Vn, Vd, ir.current_location->FPCR().RMode());
}

bool TranslatorVisitor::FRINT64Z_float(Imm<2> type, Vec Vn, Vec Vd) {
    return ScalarOperation(*this, type, 64, Vn, Vd, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::FRINT64X_float(Imm<2> type, Vec Vn, Vec Vd) {
    return ScalarOperation(*this, type, 64, Vn, Vd, ir.current_location->FPCR().RMode());
}

bool TranslatorVisitor::FRINT32Z_1(bool Q, bool sz, Vec Vn, Vec Vd) {
    return VectorOperation(*this, Q, sz, 32, Vn, Vd, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::FRINT32X_1(bool Q, bool sz, Vec Vn, Vec Vd) {
    return VectorOperation(*this, Q, sz, 32, Vn, Vd, ir.current_location->FPCR().RMode());
}

bool TranslatorVisitor::FRINT64Z_1(bool Q, bool sz, Vec Vn, Vec Vd) {
    return VectorOperation(*this, Q, sz, 64, Vn, Vd, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::FRINT64X_1(bool Q, bool sz, Vec Vn, Vec Vd) {
    return VectorOperation(*this, Q, sz, 64, Vn, Vd, ir.current_location->FPCR().RMode());
}

/// The integer part modulo 2^32, and Z if converting the result back gives the operand, bit for bit. What does not fit in
/// 64 bits is a multiple of 2^11, so the part above 2^32 comes off exactly: the quotient and the fused remainder are exact.
/// An infinity leaves a NaN, which converts to zero. The cumulative exceptions are those of the steps, not of FPToFixedJS().
bool TranslatorVisitor::FJCVTZS(Vec Vn, Reg Rd) {
    const IR::U64 operand = V_scalar(64, Vn);
    const IR::U64 scaled = ir.FPMul(operand, ir.Imm64(0x3DF0000000000000));  // 2^-32
    const IR::U64 quotient = ir.FPRoundInt(scaled, FP::RoundingMode::TowardsZero, false);
    const IR::U64 remainder = ir.FPMulAdd(operand, quotient, ir.Imm64(0xC1F0000000000000));  // -2^32
    const IR::U32 result = ir.LeastSignificantWord(ir.FPToFixedS64(remainder, 0, FP::RoundingMode::TowardsZero));

    const IR::U64 back = ir.FPSignedFixedToDouble(result, 0, FP::RoundingMode::ToNearest_TieEven);
    const IR::U64 difference = ir.Eor(back, operand);
    const IR::U64 is_different = ir.LogicalShiftRight(ir.Or(difference, ir.Sub(ir.Imm64(0), difference)), ir.Imm8(63));

    X(32, Rd, result);
    ir.SetNZCVRaw(ir.LogicalShiftLeft(ir.Eor(ir.LeastSignificantWord(is_different), ir.Imm32(1)), ir.Imm8(30)));
    return true;
}

}  // namespace Dynarmic::A64
