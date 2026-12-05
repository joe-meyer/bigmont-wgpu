//! Modular exponentiation by the base-2 ladder, on the CPU, as a Fermat test: `2^(n-1) = 1 (mod n)`.
//!
//! [`fermat_base2`] is the plain test. [`fermat_base2_gec`] runs the same ladder under the
//! Gerbicz-Li error check (the algorithm of `megamath_support::gerbicz_model` and of the GPU's checked
//! runs), so a silent arithmetic error on the CPU is reported as [`Verdict::Retest`] instead of a
//! wrong verdict. The names stay Fermat-specific for now; the spec's generic `modexp` with a Gerbicz
//! mode (and `primality::Fermat` over it) arrives with the GPU side in step 5c.

use crate::arith::montgomery::cpu::{Mont, MontOps, to_limbs};
use crate::arith::montgomery::{GEC_BLOCK, gec_blocks, gec_window_sum_words};
use crate::primality::Verdict;
use num_bigint::BigUint;
use num_traits::One;

/// Base-2 Fermat test: 2^(n-1) = 1 (mod n); same semantics as `megamath_support::fermat_base2`.
pub fn fermat_base2(n: &BigUint) -> bool {
    let two = BigUint::from(2u32);
    if n < &two {
        return false;
    }
    if n == &two {
        return true;
    }
    if !n.bit(0) {
        return false;
    }
    let w = n.to_u64_digits().len();
    let nl = to_limbs(n, w);
    let ctx = Mont::new(&nl);
    let tlen = ctx.scratch_len();
    let r = (BigUint::one() << (64 * w)) % n; // Montgomery form of 1
    let one_m = to_limbs(&r, w);
    let mut x = to_limbs(&((&r << 1u32) % n), w); // Montgomery form of 2 (top exponent bit)
    let e = n - 1u32;
    let nbits = e.bits();
    let mut t = vec![0u64; tlen];
    let mut y = vec![0u64; w];
    for i in (0..nbits - 1).rev() {
        ctx.sqr(&x, &mut y, &mut t);
        x.copy_from_slice(&y);
        if e.bit(i) {
            ctx.double(&mut x);
        }
    }
    x == one_m
}

/// Ladder iteration `i` of the base-2 Fermat ladder over `e` (`bits` bits): x <- x^2, then x <- 2x
/// if bit `bits - 2 - i` of `e` is set. `y` is scratch of length w.
fn ladder_step<M: MontOps>(
    ops: &mut M,
    e: &BigUint,
    bits: u32,
    i: u32,
    x: &mut [u64],
    y: &mut [u64],
    t: &mut [u64],
) {
    ops.sqr(x, y, t);
    x.copy_from_slice(y);
    if e.bit(u64::from(bits - 2 - i)) {
        ops.double(x);
    }
}

/// Base-2 Fermat test under the Gerbicz error check; the degenerate inputs follow
/// [`fermat_base2`] (below 2 or even is `Composite`, 2 is `ProbablePrime`). See [`fermat_base2_gec_with`].
pub fn fermat_base2_gec(n: &BigUint) -> Verdict {
    fermat_base2_gec_with(n, |m| m)
}

/// [`fermat_base2_gec`] with its arithmetic done by `wrap(Mont::new(n))`; production passes the
/// identity, tests pass a faulty adapter.
///
/// The algorithm is the GPU path's on fully reduced values (so equal mod n means equal limbs): blocks
/// of `GEC_BLOCK` (40) ladder iterations, `A = B = 1~` and `y_prev = x = 2~` at the start, and at the
/// end of each block `A = A * y_prev`, `B = B * x`, `y_prev = x`. After the last full block the
/// remaining `(bits - 1) % 40` iterations (the whole run when there is no full block) run on `x`
/// and again on the copy in `y_prev`; the two must agree. With at least one block, `A` squared 40
/// times and multiplied by `2^(sum V)` (from `1~` by the same ladder over the bits of the window sum)
/// must equal `B`. Any mismatch is [`Verdict::Retest`]; otherwise the verdict is `ProbablePrime` iff `x == 1~`.
pub fn fermat_base2_gec_with<M: MontOps>(n: &BigUint, wrap: impl FnOnce(Mont) -> M) -> Verdict {
    let two = BigUint::from(2u32);
    if n < &two {
        return Verdict::Composite;
    }
    if n == &two {
        return Verdict::ProbablePrime;
    }
    if !n.bit(0) {
        return Verdict::Composite;
    }
    let w = n.to_u64_digits().len();
    let nl = to_limbs(n, w);
    let mont = Mont::new(&nl);
    let tlen = mont.scratch_len();
    let mut ops = wrap(mont);
    let r = (BigUint::one() << (64 * w)) % n; // Montgomery form of 1
    let one_m = to_limbs(&r, w);
    let two_m = to_limbs(&((&r << 1u32) % n), w); // Montgomery form of 2 (top exponent bit)
    let e = n - 1u32;
    let bits = u32::try_from(n.bits()).expect("candidate too large");
    let iters = bits - 1;
    let blocks = gec_blocks(bits, GEC_BLOCK);
    let full = blocks * GEC_BLOCK;
    let mut t = vec![0u64; tlen];
    let mut y = vec![0u64; w];
    let mut x = two_m.clone();
    let mut y_prev = two_m;
    let (mut a, mut b) = (one_m.clone(), one_m.clone());
    for i in 0..full {
        ladder_step(&mut ops, &e, bits, i, &mut x, &mut y, &mut t);
        if (i + 1) % GEC_BLOCK == 0 {
            ops.mul(&a, &y_prev, &mut y, &mut t);
            a.copy_from_slice(&y);
            ops.mul(&b, &x, &mut y, &mut t);
            b.copy_from_slice(&y);
            y_prev.copy_from_slice(&x);
        }
    }
    // The tail belongs to no block: compute it twice, on x and on the copy of it in y_prev.
    for i in full..iters {
        ladder_step(&mut ops, &e, bits, i, &mut x, &mut y, &mut t);
    }
    for i in full..iters {
        ladder_step(&mut ops, &e, bits, i, &mut y_prev, &mut y, &mut t);
    }
    if x != y_prev {
        return Verdict::Retest;
    }
    if blocks > 0 {
        // A^(2^40) * 2^(sum V) == B.
        for _ in 0..GEC_BLOCK {
            ops.sqr(&a, &mut y, &mut t);
            a.copy_from_slice(&y);
        }
        let sum = gec_window_sum_words(&e.to_u32_digits(), bits, GEC_BLOCK);
        let mut p = one_m.clone();
        for k in (0..64 - sum.leading_zeros()).rev() {
            ops.sqr(&p, &mut y, &mut t);
            p.copy_from_slice(&y);
            if (sum >> k) & 1 == 1 {
                ops.double(&mut p);
            }
        }
        ops.mul(&a, &p, &mut y, &mut t);
        if y != b {
            return Verdict::Retest;
        }
    }
    if x == one_m {
        Verdict::ProbablePrime
    } else {
        Verdict::Composite
    }
}
