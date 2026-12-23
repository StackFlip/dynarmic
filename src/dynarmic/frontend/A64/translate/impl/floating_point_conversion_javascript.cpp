/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

// FJCVTZS (FEAT_JSCVT).

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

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
