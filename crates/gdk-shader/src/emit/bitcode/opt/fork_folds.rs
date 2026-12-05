//! Scalar peepholes ported from ReVictory-RDNA3's `victory-dxil/src/bitcode/opt.rs`.
//! The pass mask lets the established compiler and each narrower rule be measured independently.

use super::{
    Bin, Cast, Const, FOLD_BITCAST_SELECT, FOLD_INTEGER, FOLD_INTRINSICS, FOLD_PACKED, FOLD_SELECT,
    Module, Op, Ty, TypeDef, V, mask, pred, signed,
};

enum IntegerFold {
    Value(V),
    Instruction(Op),
}

impl Module {
    pub(super) fn fold_fork(&mut self, i: u32, passes: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let op = match self.insts[i as usize].op {
            Op::Bin(op, a, b) if passes & FOLD_INTEGER != 0 => {
                let bits = self.int_bits(ty)?;
                if matches!(op, Bin::Xor | Bin::Sub) && a == b {
                    return Some(self.k(ty, bits, 0));
                }
                match self.fold_integer(ty, bits, op, a, b)? {
                    IntegerFold::Value(value) => return Some(value),
                    IntegerFold::Instruction(op) => op,
                }
            }
            Op::Select(c, t, f) if passes & FOLD_SELECT != 0 => {
                let V::Inst(c) = c else { return None };
                let Op::Bin(Bin::Xor, a, b) = self.insts[c as usize].op else {
                    return None;
                };
                let other = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, 1))) => a,
                    (Some((1, 1)), None) => b,
                    _ => return None,
                };
                Op::Select(other, f, t)
            }
            Op::Cmp(p @ (pred::EQ | pred::NE), a, b) if passes & FOLD_SELECT != 0 => {
                let (select, compare) = self.one_constant(a, b)?;
                let V::Inst(select) = select else { return None };
                let Op::Select(c, t, f) = self.insts[select as usize].op else {
                    return None;
                };
                let matches = |v| Some((self.int_k(v)?.1 == compare) == (p == pred::EQ));
                let (t, f) = (matches(t)?, matches(f)?);
                if t == f {
                    return Some(self.bool(t));
                }
                if t {
                    return Some(c);
                }
                Op::Bin(Bin::Xor, c, self.bool(true))
            }
            Op::Cast(Cast::Bitcast, V::Inst(x)) if passes & FOLD_BITCAST_SELECT != 0 => {
                let Op::Select(c, a, b) = self.insts[x as usize].op else {
                    return None;
                };
                Op::Select(c, self.uncast(ty, a)?, self.uncast(ty, b)?)
            }
            Op::Cast(Cast::Trunc, x) if passes & FOLD_PACKED != 0 => {
                if self.int_bits(ty) != Some(16) || self.int_bits(self.type_of(x)) != Some(32) {
                    return None;
                }
                match self.bin_parts(x)? {
                    (Bin::Or, a, b) => {
                        // A shift of 16 to 31 leaves the entire low half zero.
                        let high = |v| {
                            matches!(self.bin_parts(v), Some((Bin::Shl, _, s))
                            if self.int_k(s).is_some_and(|(_, s)| (16..32).contains(&s)))
                        };
                        if high(b) {
                            Op::Cast(Cast::Trunc, a)
                        } else if high(a) {
                            Op::Cast(Cast::Trunc, b)
                        } else {
                            return None;
                        }
                    }
                    (Bin::LShr, packed, s) if self.int_k(s).is_some_and(|(_, n)| n == 16) => {
                        return self.packed_high(ty, packed);
                    }
                    _ => return None,
                }
            }
            Op::Call(..) if passes & FOLD_INTRINSICS != 0 => {
                return self.fold_intrinsic(i, ty, changed);
            }
            _ => return None,
        };
        self.insts[i as usize].op = op;
        *changed = true;
        None
    }

    fn one_constant(&self, a: V, b: V) -> Option<(V, u64)> {
        match (self.int_k(a), self.int_k(b)) {
            (None, Some((_, k))) => Some((a, k)),
            (Some((_, k)), None) => Some((b, k)),
            _ => None,
        }
    }

    fn bin_parts(&self, v: V) -> Option<(Bin, V, V)> {
        let V::Inst(v) = v else { return None };
        match self.insts[v as usize].op {
            Op::Bin(op, a, b) => Some((op, a, b)),
            _ => None,
        }
    }

    fn fold_integer(&mut self, ty: Ty, bits: u32, op: Bin, a: V, b: V) -> Option<IntegerFold> {
        let (x, k2) = match op {
            Bin::Add | Bin::And | Bin::Or | Bin::Xor => self.one_constant(a, b)?,
            Bin::Sub | Bin::Shl | Bin::LShr | Bin::AShr => (a, self.int_k(b)?.1),
            _ => return None,
        };
        let all = mask(bits);
        if op == Bin::And
            && let V::Inst(index) = x
        {
            let known = match self.insts[index as usize].op {
                Op::Cast(Cast::ZExt, v) => self.int_bits(self.type_of(v)).map(mask),
                Op::Bin(shift @ (Bin::Shl | Bin::LShr), _, amount) => {
                    let k = self.int_k(amount)?.1;
                    if k >= u64::from(bits) {
                        return None;
                    }
                    Some(if shift == Bin::Shl {
                        (all << k) & all
                    } else {
                        all >> k
                    })
                }
                _ => None,
            };
            if known.is_some_and(|set| k2 & set == set) {
                return Some(IntegerFold::Value(x));
            }
        }
        let (inner, a, b) = self.bin_parts(x)?;
        if matches!(op, Bin::Shl | Bin::LShr | Bin::AShr) {
            let k1 = self.int_k(b)?.1;
            if inner != op || k1 >= u64::from(bits) || k2 >= u64::from(bits) {
                return None;
            }
            let total = k1 + k2;
            if total >= u64::from(bits) && op != Bin::AShr {
                return Some(IntegerFold::Value(self.k(ty, bits, 0)));
            }
            let amount = self.k(ty, bits, total.min(u64::from(bits - 1)));
            return Some(IntegerFold::Instruction(Op::Bin(op, a, amount)));
        }
        let (base, k1) = if inner == Bin::Sub {
            (a, self.int_k(b)?.1)
        } else {
            self.one_constant(a, b)?
        };
        let (combined, value) = match (op, inner) {
            (Bin::Add, Bin::Add) => (Bin::Add, k1.wrapping_add(k2)),
            (Bin::Add, Bin::Sub) => (Bin::Add, k2.wrapping_sub(k1)),
            (Bin::Sub, Bin::Add) => (Bin::Add, k1.wrapping_sub(k2)),
            (Bin::Sub, Bin::Sub) => (Bin::Sub, k1.wrapping_add(k2)),
            (Bin::And, Bin::And) => (op, k1 & k2),
            (Bin::Or, Bin::Or) => (op, k1 | k2),
            (Bin::Xor, Bin::Xor) => (op, k1 ^ k2),
            _ => return None,
        };
        Some(IntegerFold::Instruction(Op::Bin(
            combined,
            base,
            self.k(ty, bits, value),
        )))
    }

    fn uncast(&mut self, ty: Ty, arm: V) -> Option<V> {
        match arm {
            V::Inst(a) => match self.insts[a as usize].op {
                Op::Cast(Cast::Bitcast, x) if self.type_of(x) == ty => Some(x),
                _ => None,
            },
            V::Const(a) => match self.consts[a as usize] {
                (from, Const::Int(x))
                    if self.int_bits(from) == Some(32)
                        && self.types[ty.0 as usize] == TypeDef::Float =>
                {
                    Some(self.f32(x as u32))
                }
                (_, Const::Float(x)) if self.int_bits(ty) == Some(32) => {
                    Some(self.k(ty, 32, u64::from(x)))
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn packed_high(&self, ty: Ty, pack: V) -> Option<V> {
        let (Bin::Or, a, b) = self.bin_parts(pack)? else {
            return None;
        };
        let low_half = |x| {
            if let Some((_, value)) = self.int_k(x) {
                return value <= u64::from(u16::MAX);
            }
            let V::Inst(i) = x else { return false };
            match self.insts[i as usize].op {
                Op::Cast(Cast::ZExt, value) => self
                    .int_bits(self.type_of(value))
                    .is_some_and(|width| width <= 16),
                Op::Bin(Bin::And, a, b) => self
                    .int_k(a)
                    .or_else(|| self.int_k(b))
                    .is_some_and(|(_, k)| k <= u64::from(u16::MAX)),
                _ => false,
            }
        };
        let high_half = |x| {
            let (Bin::Shl, V::Inst(wide), shift) = self.bin_parts(x)? else {
                return None;
            };
            if self.int_k(shift)?.1 != 16 {
                return None;
            }
            let Op::Cast(Cast::ZExt | Cast::SExt, narrow) = self.insts[wide as usize].op else {
                return None;
            };
            (self.type_of(narrow) == ty).then_some(narrow)
        };
        if low_half(a) {
            high_half(b)
        } else if low_half(b) {
            high_half(a)
        } else {
            None
        }
    }

    fn fold_intrinsic(&mut self, i: u32, ty: Ty, changed: &mut bool) -> Option<V> {
        let Op::Call(func, ref args) = self.insts[i as usize].op else {
            return None;
        };
        let code = self.int_k(*args.first()?)?.1;
        match (self.funcs[func as usize].name.as_str(), code, &args[1..]) {
            ("dx.op.unary.f32", 6 | 7, &[x]) => {
                if let V::Const(c) = x
                    && let Const::Float(bits) = self.consts[c as usize].1
                {
                    let value = f32::from_bits(bits);
                    // The converter may choose FP modes for denormals and NaNs.
                    if value.is_normal() || bits == 0 || (code == 6 && value == 0.0) {
                        return Some(self.f32(if code == 6 {
                            bits & 0x7fff_ffff
                        } else {
                            value.clamp(0.0, 1.0).to_bits()
                        }));
                    }
                }
                if let V::Inst(xi) = x
                    && let Op::Call(inner, ref args) = self.insts[xi as usize].op
                    && inner == func
                    && args
                        .first()
                        .and_then(|v| self.int_k(*v))
                        .is_some_and(|(_, k)| k == code)
                {
                    return Some(x);
                }
                None
            }
            ("dx.op.binary.i16" | "dx.op.binary.i32" | "dx.op.binary.i64", 37..=40, &[a, b]) => {
                let bits = self.int_bits(ty)?;
                let combine = |x, y| match code {
                    37 => signed(bits, x).max(signed(bits, y)) as u64,
                    38 => signed(bits, x).min(signed(bits, y)) as u64,
                    39 => u64::max(x, y),
                    _ => u64::min(x, y),
                };
                if let (Some((_, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.k(ty, bits, combine(x, y)));
                }
                if a == b {
                    return Some(a);
                }
                let (x, k2) = self.one_constant(a, b)?;
                let V::Inst(x) = x else { return None };
                let Op::Call(inner, ref operands) = self.insts[x as usize].op else {
                    return None;
                };
                let &[which, a, b] = operands.as_slice() else {
                    return None;
                };
                if inner != func || self.int_k(which)?.1 != code {
                    return None;
                }
                let (x, k1) = self.one_constant(a, b)?;
                let k = self.k(ty, bits, combine(k1, k2));
                self.insts[i as usize].op = Op::Call(func, vec![which, x, k]);
                *changed = true;
                None
            }
            _ => None,
        }
    }
}
