//! Plain (non-modular) arithmetic on multi-limb integers: little-endian `u32` limbs, signed values in
//! two's complement. The reference for the generated GPU functions in `kernel::limb_ops`, and their CPU
//! fallback.

/// `a + b` truncated to the operands' width (they must be the same length), and the carry out.
pub fn add(a: &[u32], b: &[u32]) -> (Vec<u32>, bool) {
    assert_eq!(a.len(), b.len(), "add needs equal widths");
    let mut out = Vec::with_capacity(a.len());
    let mut carry = false;
    for (&x, &y) in a.iter().zip(b) {
        let (s, c1) = x.overflowing_add(y);
        let (s, c2) = s.overflowing_add(u32::from(carry));
        out.push(s);
        carry = c1 | c2;
    }
    (out, carry)
}

/// `a - b` truncated to the operands' width (same length), and the borrow out.
pub fn sub(a: &[u32], b: &[u32]) -> (Vec<u32>, bool) {
    assert_eq!(a.len(), b.len(), "sub needs equal widths");
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = false;
    for (&x, &y) in a.iter().zip(b) {
        let (d, b1) = x.overflowing_sub(y);
        let (d, b2) = d.overflowing_sub(u32::from(borrow));
        out.push(d);
        borrow = b1 | b2;
    }
    (out, borrow)
}

/// Two's complement negation at the operand's width.
pub fn neg(a: &[u32]) -> Vec<u32> {
    sub(&vec![0; a.len()], a).0
}

/// The unsigned full product of `a` and `b`: `a.len() + b.len()` limbs (schoolbook).
pub fn mul(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut r = vec![0u32; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u64;
        for (j, &y) in b.iter().enumerate() {
            // x*y + r + carry <= (2^32-1)^2 + 2 (2^32-1) = 2^64 - 1: no overflow.
            let t = u64::from(x) * u64::from(y) + u64::from(r[i + j]) + carry;
            r[i + j] = t as u32;
            carry = t >> 32;
        }
        r[i + b.len()] = carry as u32;
    }
    r
}

/// Subtracts `x << (32 * offset)` from `r` in place, dropping the borrow out of the top.
fn sub_at(r: &mut [u32], x: &[u32], offset: usize) {
    let mut borrow = false;
    for (j, &y) in x.iter().enumerate() {
        let (d, b1) = r[offset + j].overflowing_sub(y);
        let (d, b2) = d.overflowing_sub(u32::from(borrow));
        r[offset + j] = d;
        borrow = b1 | b2;
    }
}

/// The signed full product of two's-complement `a` and `b`: `a.len() + b.len()` limbs.
///
/// With `A = a - 2^(32 la) [a < 0]` and `B = b - 2^(32 lb) [b < 0]` read as unsigned, the signed
/// product is `a b - 2^(32 la) [a < 0] b - 2^(32 lb) [b < 0] a` modulo `2^(32 (la + lb))` (the
/// `[a < 0][b < 0]` term vanishes modulo that power).
pub fn smul(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut r = mul(a, b);
    if a.last().is_some_and(|t| t & 0x8000_0000 != 0) {
        sub_at(&mut r, b, a.len());
    }
    if b.last().is_some_and(|t| t & 0x8000_0000 != 0) {
        sub_at(&mut r, a, b.len());
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::{BigInt, BigUint};

    fn unsigned(l: &[u32]) -> BigUint {
        BigUint::from_slice(l)
    }

    fn signed(l: &[u32]) -> BigInt {
        let u = BigInt::from(unsigned(l));
        if l.last().is_some_and(|t| t & 0x8000_0000 != 0) {
            u - (BigInt::from(1) << (32 * l.len()))
        } else {
            u
        }
    }

    /// `v` modulo 2^(32 limbs), as limbs.
    fn wrap(v: &BigInt, limbs: usize) -> Vec<u32> {
        let m = BigInt::from(1) << (32 * limbs);
        let r = ((v % &m) + &m) % &m;
        let mut d = r.to_biguint().expect("non-negative").to_u32_digits();
        d.resize(limbs, 0);
        d
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 32) as u32
        }
        fn limbs(&mut self, n: usize, kind: u32) -> Vec<u32> {
            match kind % 6 {
                0 => vec![0; n],
                1 => vec![u32::MAX; n],
                2 => {
                    let mut v = vec![0; n];
                    v[n - 1] = 0x8000_0000;
                    v
                }
                3 => {
                    let mut v = vec![0; n];
                    v[0] = 1;
                    v
                }
                _ => (0..n).map(|_| self.next()).collect(),
            }
        }
    }

    #[test]
    fn mul_matches_num_bigint() {
        let mut rng = Lcg(1);
        for (a, b) in [(1, 1), (1, 3), (3, 1), (2, 2), (4, 7), (16, 16)] {
            for t in 0..60 {
                let (x, y) = (rng.limbs(a, t), rng.limbs(b, t / 6));
                let want = wrap(&BigInt::from(unsigned(&x) * unsigned(&y)), a + b);
                assert_eq!(mul(&x, &y), want, "{a}x{b} case {t}: {x:x?} * {y:x?}");
            }
        }
    }

    #[test]
    fn smul_matches_num_bigint() {
        let mut rng = Lcg(2);
        for (a, b) in [(1, 1), (1, 3), (3, 1), (2, 2), (4, 7), (16, 16)] {
            for t in 0..60 {
                let (x, y) = (rng.limbs(a, t), rng.limbs(b, t / 6));
                let want = wrap(&(signed(&x) * signed(&y)), a + b);
                assert_eq!(smul(&x, &y), want, "{a}x{b} case {t}: {x:x?} * {y:x?}");
            }
        }
    }

    #[test]
    fn add_sub_neg_match_num_bigint() {
        let mut rng = Lcg(3);
        for n in [1usize, 2, 3, 8, 16] {
            for t in 0..60 {
                let (x, y) = (rng.limbs(n, t), rng.limbs(n, t / 6));
                let sum = BigInt::from(unsigned(&x) + unsigned(&y));
                let (s, carry) = add(&x, &y);
                assert_eq!(s, wrap(&sum, n), "add {n}");
                assert_eq!(carry, sum >= (BigInt::from(1) << (32 * n)), "carry {n}");
                let (d, borrow) = sub(&x, &y);
                assert_eq!(
                    d,
                    wrap(
                        &(BigInt::from(unsigned(&x)) - BigInt::from(unsigned(&y))),
                        n
                    ),
                    "sub {n}"
                );
                assert_eq!(borrow, unsigned(&x) < unsigned(&y), "borrow {n}");
                assert_eq!(neg(&x), wrap(&(-BigInt::from(unsigned(&x))), n), "neg {n}");
            }
        }
    }
}
