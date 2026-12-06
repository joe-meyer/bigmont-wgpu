//! Karatsuba multiplication on little-endian `u32` limbs: the middle of [`super::mul_limbs`]'s ladder.

use super::limbs;

/// The smallest cut-off the recursion can use: below it the half-sums would not get shorter.
const MIN_CUTOFF: usize = 4;

/// The product of `a` and `b` as `a.len() + b.len()` limbs. Operands whose shorter side is below
/// `cutoff` limbs are multiplied by schoolbook ([`limbs::mul`]); a longer operand more than twice the
/// shorter is cut into pieces of the shorter's length.
pub fn mul(a: &[u32], b: &[u32], cutoff: usize) -> Vec<u32> {
    let mut out = vec![0u32; a.len() + b.len()];
    if a.is_empty() || b.is_empty() {
        return out;
    }
    mul_into(&mut out, a, b, cutoff.max(MIN_CUTOFF));
    out
}

/// Adds `src << (32 * offset)` into `dst`, carrying to the end. Limbs of `src` past the end of `dst`
/// must be zero (a product vector can carry zero limbs above its value).
fn add_at(dst: &mut [u32], src: &[u32], offset: usize) {
    let mut carry = 0u64;
    let mut i = 0;
    while i < src.len() || carry != 0 {
        let s = src.get(i).copied().map_or(0, u64::from);
        let Some(d) = dst.get_mut(offset + i) else {
            debug_assert!(s == 0 && carry == 0, "carry out of the product");
            return;
        };
        let t = u64::from(*d) + s + carry;
        *d = t as u32;
        carry = t >> 32;
        i += 1;
    }
}

/// Subtracts `src` from `dst` in place; `dst` must be at least `src` as a value.
fn sub_in_place(dst: &mut [u32], src: &[u32]) {
    let mut borrow = false;
    let mut i = 0;
    while i < src.len() || borrow {
        let s = src.get(i).copied().unwrap_or(0);
        let Some(d) = dst.get_mut(i) else {
            debug_assert!(s == 0 && !borrow, "subtraction below zero");
            return;
        };
        let (x, b1) = d.overflowing_sub(s);
        let (x, b2) = x.overflowing_sub(u32::from(borrow));
        *d = x;
        borrow = b1 | b2;
        i += 1;
    }
}

/// `a + b` as `max(len) + 1` limbs.
fn sum(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut out = long.to_vec();
    out.push(0);
    add_at(&mut out, short, 0);
    out
}

/// Writes `a * b` into `out` (zeroed, `a.len() + b.len()` limbs).
fn mul_into(out: &mut [u32], a: &[u32], b: &[u32], cutoff: usize) {
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if b.len() < cutoff {
        out.copy_from_slice(&limbs::mul(a, b));
        return;
    }
    if a.len() >= 2 * b.len() {
        for (i, piece) in a.chunks(b.len()).enumerate() {
            let mut p = vec![0u32; piece.len() + b.len()];
            mul_into(&mut p, piece, b, cutoff);
            add_at(out, &p, i * b.len());
        }
        return;
    }
    // a = a0 + a1 B, b = b0 + b1 B with B = 2^(32 half); a b = z0 + (z1 - z0 - z2) B + z2 B^2.
    let half = a.len().div_ceil(2);
    let (a0, a1) = a.split_at(half);
    let (b0, b1) = b.split_at(half.min(b.len()));
    let mut z0 = vec![0u32; a0.len() + b0.len()];
    mul_into(&mut z0, a0, b0, cutoff);
    let mut z2 = vec![0u32; a1.len() + b1.len()];
    if !b1.is_empty() {
        mul_into(&mut z2, a1, b1, cutoff);
    }
    let (sa, sb) = (sum(a0, a1), sum(b0, b1));
    let mut z1 = vec![0u32; sa.len() + sb.len()];
    mul_into(&mut z1, &sa, &sb, cutoff);
    sub_in_place(&mut z1, &z0);
    sub_in_place(&mut z1, &z2);
    add_at(out, &z0, 0);
    add_at(out, &z1, half);
    add_at(out, &z2, 2 * half);
}
