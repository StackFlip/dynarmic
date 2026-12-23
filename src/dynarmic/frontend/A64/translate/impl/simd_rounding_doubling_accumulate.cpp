/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

// SQRDMLAH and SQRDMLSH (FEAT_RDM). The architecture computes
//   SignedSat(((d << esize) +- 2 * n * m + (1 << (esize - 1))) >> esize)
// with unbounded integers. Every term is even, so half of each gives the same result with a shift of esize - 1. The
// halved sum fits in 2 * esize bits: d << (esize - 1) is at most 2^(2 * esize - 2) - 2^(esize - 1), which leaves room
// for the largest product, 2^(2 * esize - 2), and the rounding constant; the smallest sum is above -2^(2 * esize - 1).

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {
namespace {

enum class Accumulate {
    Add,
    Subtract,
};

IR::U128 RoundingDoublingLower(TranslatorVisitor& v, size_t esize, const IR::U128& d, const IR::U128& n, const IR::U128& m, Accumulate accumulate) {
    const size_t wide = 2 * esize;
    const u8 shift = static_cast<u8>(esize - 1);
    const IR::U128 rounding = v.ir.VectorBroadcast(wide, v.I(wide, u64{1} << (esize - 2)));
    const IR::U128 base = v.ir.VectorAdd(wide, v.ir.VectorLogicalShiftLeft(wide, v.ir.VectorSignExtend(esize, d), shift), rounding);
    const IR::U128 product = v.ir.VectorMultiplySignedWiden(esize, n, m);
    const IR::U128 sum = accumulate == Accumulate::Add ? v.ir.VectorAdd(wide, base, product) : v.ir.VectorSub(wide, base, product);
    return v.ir.VectorSignedSaturatedNarrowToSigned(wide, v.ir.VectorArithmeticShiftRight(wide, sum, shift));
}

IR::U128 RoundingDoubling(TranslatorVisitor& v, bool Q, size_t esize, const IR::U128& d, const IR::U128& n, const IR::U128& m, Accumulate accumulate) {
    const IR::U128 lo = RoundingDoublingLower(v, esize, d, n, m, accumulate);
    if (!Q) {
        return lo;
    }
    const auto upper = [&](const IR::U128& a) { return v.ir.VectorRotateWholeVectorRight(a, 64); };
    return v.ir.VectorInterleaveLower(64, lo, RoundingDoublingLower(v, esize, upper(d), upper(n), upper(m), accumulate));
}

bool IsReserved(Imm<2> size) {
    return size == 0b00 || size == 0b11;
}

bool VectorOperation(TranslatorVisitor& v, bool Q, Imm<2> size, Vec Vm, Vec Vn, Vec Vd, Accumulate accumulate) {
    if (IsReserved(size)) {
        return v.ReservedValue();
    }
    const size_t esize = 8 << size.ZeroExtend();
    const size_t datasize = Q ? 128 : 64;
    v.V(datasize, Vd, RoundingDoubling(v, Q, esize, v.V(datasize, Vd), v.V(datasize, Vn), v.V(datasize, Vm), accumulate));
    return true;
}

/// The other elements are zero, so they neither saturate nor reach the result.
bool ScalarOperation(TranslatorVisitor& v, size_t esize, const IR::UAny& m, Vec Vn, Vec Vd, Accumulate accumulate) {
    const auto operand = [&](Vec vec) { return v.ir.ZeroExtendToQuad(v.V_scalar(esize, vec)); };
    const IR::U128 result = RoundingDoubling(v, false, esize, operand(Vd), operand(Vn), v.ir.ZeroExtendToQuad(m), accumulate);
    v.V_scalar(esize, Vd, v.ir.VectorGetElement(esize, result, 0));
    return true;
}

bool Scalar(TranslatorVisitor& v, Imm<2> size, Vec Vm, Vec Vn, Vec Vd, Accumulate accumulate) {
    if (IsReserved(size)) {
        return v.ReservedValue();
    }
    const size_t esize = 8 << size.ZeroExtend();
    return ScalarOperation(v, esize, v.V_scalar(esize, Vm), Vn, Vd, accumulate);
}

struct Element {
    Vec vec;
    size_t index;
};

Element IndexedElement(Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H) {
    if (size == 0b01) {
        return {Vmlo.ZeroExtend<Vec>(), concatenate(H, L, M).ZeroExtend()};
    }
    return {concatenate(M, Vmlo).ZeroExtend<Vec>(), concatenate(H, L).ZeroExtend()};
}

bool VectorByElement(TranslatorVisitor& v, bool Q, Imm<2> size, const Element& element, Vec Vn, Vec Vd, Accumulate accumulate) {
    if (IsReserved(size)) {
        return v.ReservedValue();
    }
    const size_t esize = 8 << size.ZeroExtend();
    const size_t datasize = Q ? 128 : 64;
    const IR::U128 m = v.ir.VectorBroadcastElement(esize, v.V(128, element.vec), element.index);
    v.V(datasize, Vd, RoundingDoubling(v, Q, esize, v.V(datasize, Vd), v.V(datasize, Vn), m, accumulate));
    return true;
}

bool ScalarByElement(TranslatorVisitor& v, Imm<2> size, const Element& element, Vec Vn, Vec Vd, Accumulate accumulate) {
    if (IsReserved(size)) {
        return v.ReservedValue();
    }
    const size_t esize = 8 << size.ZeroExtend();
    return ScalarOperation(v, esize, v.ir.VectorGetElement(esize, v.V(128, element.vec), element.index), Vn, Vd, accumulate);
}

}  // Anonymous namespace

bool TranslatorVisitor::SQRDMLAH_vec_1(Imm<2> size, Vec Vm, Vec Vn, Vec Vd) {
    return Scalar(*this, size, Vm, Vn, Vd, Accumulate::Add);
}

bool TranslatorVisitor::SQRDMLAH_vec_2(bool Q, Imm<2> size, Vec Vm, Vec Vn, Vec Vd) {
    return VectorOperation(*this, Q, size, Vm, Vn, Vd, Accumulate::Add);
}

bool TranslatorVisitor::SQRDMLSH_vec_1(Imm<2> size, Vec Vm, Vec Vn, Vec Vd) {
    return Scalar(*this, size, Vm, Vn, Vd, Accumulate::Subtract);
}

bool TranslatorVisitor::SQRDMLSH_vec_2(bool Q, Imm<2> size, Vec Vm, Vec Vn, Vec Vd) {
    return VectorOperation(*this, Q, size, Vm, Vn, Vd, Accumulate::Subtract);
}

bool TranslatorVisitor::SQRDMLAH_elt_1(Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return ScalarByElement(*this, size, IndexedElement(size, L, M, Vmlo, H), Vn, Vd, Accumulate::Add);
}

bool TranslatorVisitor::SQRDMLAH_elt_2(bool Q, Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return VectorByElement(*this, Q, size, IndexedElement(size, L, M, Vmlo, H), Vn, Vd, Accumulate::Add);
}

bool TranslatorVisitor::SQRDMLSH_elt_1(Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return ScalarByElement(*this, size, IndexedElement(size, L, M, Vmlo, H), Vn, Vd, Accumulate::Subtract);
}

bool TranslatorVisitor::SQRDMLSH_elt_2(bool Q, Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return VectorByElement(*this, Q, size, IndexedElement(size, L, M, Vmlo, H), Vn, Vd, Accumulate::Subtract);
}

}  // namespace Dynarmic::A64
