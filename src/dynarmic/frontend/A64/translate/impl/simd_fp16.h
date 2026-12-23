/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

/// The half-precision value of a 32- or 64-bit fixed-point integer, rounded once with the mode of FPCR.
IR::U16 FixedToHalfScalar(TranslatorVisitor& v, const IR::U32U64& value, size_t fbits, bool is_signed);

/// Converts 16-bit fixed-point elements to half precision, or half precision to them rounding towards zero.
IR::U128 ConvertFixedHalf(TranslatorVisitor& v, bool Q, const IR::U128& operand, u8 fbits, bool is_signed, bool to_float);

}  // namespace Dynarmic::A64
