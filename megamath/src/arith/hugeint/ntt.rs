//! The three-prime number-theoretic transform multiply on the CPU: the reference and the fallback of
//! the GPU multiply, and the home of the constants both share.
//!
//! The 32-bit limbs of the operands are the coefficients. Each product coefficient is below
//! `min(la, lb) * (2^32 - 1)^2`, and the three primes' product is about 2^90.47, so the three residues
//! determine every coefficient exactly while `min(la, lb) <= 2^26` (`tests/support/tests/p0_assumptions.rs`
//! re-derives the primes, their roots and that bound). The schedule is the one the GPU kernels run:
//! a decimation-in-frequency transform (natural order in, bit-reversed out), the pointwise product
//! in that order, a decimation-in-time inverse (bit-reversed in, natural out), so no permutation is
//! ever applied. Values are plain residues; only the twiddle table is in Montgomery form, so a
//! Montgomery product with a twiddle is an ordinary modular product.

/// The most limbs a convolution may have on the CPU: both smaller primes have `2^26` roots of unity.
pub const MAX_LEN: usize = 1 << 26;

/// `log2` of [`MAX_LEN`].
pub const MAX_LOG2: u32 = 26;

/// A prime `p = k 2^e + 1` below `2^31` with its Montgomery constants (`R = 2^32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NttPrime {
    /// The prime.
    pub p: u32,
    /// A primitive root modulo `p`.
    pub root: u32,
    /// `-p^-1 mod 2^32`.
    pub ninv: u32,
    /// `R mod p`: the Montgomery form of 1.
    pub r: u32,
    /// `R^2 mod p`.
    pub r2: u32,
}

impl NttPrime {
    /// The constants of `p` (odd, below `2^31`) with primitive root `root`.
    pub const fn new(p: u32, root: u32) -> NttPrime {
        let mut inv = p;
        let mut i = 0;
        while i < 5 {
            inv = inv.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(inv)));
            i += 1;
        }
        let r = ((1u64 << 32) % p as u64) as u32;
        let r2 = ((r as u64 * r as u64) % p as u64) as u32;
        NttPrime {
            p,
            root,
            ninv: inv.wrapping_neg(),
            r,
            r2,
        }
    }

    /// Montgomery product: `a b R^-1 mod p` for `a, b < p`.
    #[inline]
    pub fn mont(&self, a: u32, b: u32) -> u32 {
        let t = u64::from(a) * u64::from(b);
        let m = (t as u32).wrapping_mul(self.ninv);
        // t + m p is divisible by 2^32 and below p 2^32 + 2^32 p, so the quotient is below 2 p.
        let u = ((t + u64::from(m) * u64::from(self.p)) >> 32) as u32;
        if u >= self.p { u - self.p } else { u }
    }

    /// `a + b mod p`.
    #[inline]
    pub fn add(&self, a: u32, b: u32) -> u32 {
        let s = a + b;
        if s >= self.p { s - self.p } else { s }
    }

    /// `a - b mod p`.
    #[inline]
    pub fn sub(&self, a: u32, b: u32) -> u32 {
        if a >= b { a - b } else { a + self.p - b }
    }

    /// `base^exp mod p` (plain values).
    pub fn pow(&self, base: u32, mut exp: u64) -> u32 {
        let (p, mut b, mut r) = (u64::from(self.p), u64::from(base) % u64::from(self.p), 1u64);
        while exp > 0 {
            if exp & 1 == 1 {
                r = r * b % p;
            }
            b = b * b % p;
            exp >>= 1;
        }
        r as u32
    }

    /// The Montgomery form of `x`: `x R mod p`.
    pub fn to_mont(&self, x: u32) -> u32 {
        (u64::from(x) * u64::from(self.r) % u64::from(self.p)) as u32
    }

    /// A primitive `2^log2n`-th root of unity.
    pub fn root_of_unity(&self, log2n: u32) -> u32 {
        self.pow(self.root, u64::from(self.p - 1) >> log2n)
    }

    /// The constant `K = R^2 / n mod p` (`n = 2^log2n`) whose Montgomery product with a raw inverse
    /// transform output yields the true coefficient: the pointwise product and this scale together
    /// leave exactly one factor `R / n` to undo.
    pub fn scale(&self, log2n: u32) -> u32 {
        let n_inv = self.pow(1 << log2n, u64::from(self.p) - 2);
        (u64::from(self.r2) * u64::from(n_inv) % u64::from(self.p)) as u32
    }
}

/// The three primes, largest first, with the roots the design names.
pub const PRIMES: [NttPrime; 3] = [
    NttPrime::new(2_013_265_921, 31),
    NttPrime::new(1_811_939_329, 13),
    NttPrime::new(469_762_049, 3),
];

/// The constants of the Garner reconstruction from three residues to the value modulo the product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Garner {
    /// `p0^-1 mod p1`, in Montgomery form modulo `p1`.
    pub c1m: u32,
    /// `p0 mod p2`, in Montgomery form modulo `p2`.
    pub p0m2: u32,
    /// `(p0 p1)^-1 mod p2`, in Montgomery form modulo `p2`.
    pub c2m: u32,
    /// `p0 p1` (below `2^62`).
    pub p01: u64,
}

impl Garner {
    /// The constants for [`PRIMES`].
    pub fn new() -> Garner {
        let [q0, q1, q2] = PRIMES;
        let c1 = q1.pow(q0.p % q1.p, u64::from(q1.p) - 2);
        let c2 = q2.pow(
            (u64::from(q0.p) * u64::from(q1.p) % u64::from(q2.p)) as u32,
            u64::from(q2.p) - 2,
        );
        Garner {
            c1m: q1.to_mont(c1),
            p0m2: q2.to_mont(q0.p % q2.p),
            c2m: q2.to_mont(c2),
            p01: u64::from(q0.p) * u64::from(q1.p),
        }
    }

    /// The value `x < p0 p1 p2` with residues `r` (already scaled), as three little-endian words:
    /// `x = v0 + p0 v1 + p0 p1 v2` with `v0 = r0`, `v1` and `v2` from the mixed-radix steps.
    pub fn combine(&self, r: [u32; 3]) -> [u32; 3] {
        let [q0, q1, q2] = PRIMES;
        let v0 = r[0];
        let v1 = q1.mont(q1.sub(r[1], v0 % q1.p), self.c1m);
        let y = q2.add(v0 % q2.p, q2.mont(v1 % q2.p, self.p0m2));
        let v2 = q2.mont(q2.sub(r[2], y), self.c2m);
        let low = u64::from(v0) + u64::from(q0.p) * u64::from(v1);
        let (l1, h1) = (self.p01 & 0xffff_ffff, self.p01 >> 32);
        let (a, b) = (l1 * u64::from(v2), h1 * u64::from(v2));
        let a1 = (a >> 32) + (b & 0xffff_ffff);
        let a2 = (b >> 32) + (a1 >> 32);
        let s0 = (a & 0xffff_ffff) + (low & 0xffff_ffff);
        let s1 = (a1 & 0xffff_ffff) + (low >> 32) + (s0 >> 32);
        [s0 as u32, s1 as u32, (a2 + (s1 >> 32)) as u32]
    }
}

impl Default for Garner {
    fn default() -> Self {
        Garner::new()
    }
}

/// Whether a product of `la` by `lb` limbs fits a transform of at most [`MAX_LEN`] points.
pub fn check_len(la: usize, lb: usize) -> Result<(), String> {
    let conv = (la + lb).saturating_sub(1);
    if conv > MAX_LEN {
        return Err(format!(
            "a product of {la} by {lb} limbs needs a transform of {conv} points, over the {MAX_LEN} the primes support"
        ));
    }
    Ok(())
}

/// `T[i] = w^i` in Montgomery form for `i < count`.
pub fn twiddle_table(prime: &NttPrime, w: u32, count: usize) -> Vec<u32> {
    let wm = prime.to_mont(w);
    let mut table = Vec::with_capacity(count);
    let mut cur = prime.r;
    for _ in 0..count {
        table.push(cur);
        cur = prime.mont(cur, wm);
    }
    table
}

/// Forward transform, decimation in frequency: natural order in, bit-reversed order out.
/// `table` holds the first `a.len() / 2` powers of a primitive `a.len()`-th root, Montgomery form.
pub fn forward(prime: &NttPrime, a: &mut [u32], table: &[u32]) {
    let n = a.len();
    let mut h = n / 2;
    while h >= 1 {
        let stride = n / (2 * h);
        for block in a.chunks_exact_mut(2 * h) {
            let (lo, hi) = block.split_at_mut(h);
            for j in 0..h {
                let (u, v) = (lo[j], hi[j]);
                lo[j] = prime.add(u, v);
                hi[j] = prime.mont(prime.sub(u, v), table[j * stride]);
            }
        }
        h /= 2;
    }
}

/// Inverse transform, decimation in time, without the `1/n` scale: bit-reversed order in, natural out.
/// `table` holds powers of the inverse root.
pub fn inverse(prime: &NttPrime, a: &mut [u32], table: &[u32]) {
    let n = a.len();
    let mut h = 1;
    while h < n {
        let stride = n / (2 * h);
        for block in a.chunks_exact_mut(2 * h) {
            let (lo, hi) = block.split_at_mut(h);
            for j in 0..h {
                let u = lo[j];
                let v = prime.mont(hi[j], table[j * stride]);
                lo[j] = prime.add(u, v);
                hi[j] = prime.sub(u, v);
            }
        }
        h *= 2;
    }
}

/// The residues of `a * b` modulo `prime`, `n` of them (`n` a power of two, at least the convolution
/// length), before the scale of [`NttPrime::scale`].
fn residues(prime: &NttPrime, a: &[u32], b: &[u32], n: usize) -> Vec<u32> {
    let log2n = n.trailing_zeros();
    let w = prime.root_of_unity(log2n);
    let forward_table = twiddle_table(prime, w, n / 2);
    let inverse_table = twiddle_table(prime, prime.pow(w, u64::from(prime.p) - 2), n / 2);
    let load = |x: &[u32]| {
        let mut v = vec![0u32; n];
        for (d, &s) in v.iter_mut().zip(x) {
            *d = s % prime.p;
        }
        v
    };
    let (mut fa, mut fb) = (load(a), load(b));
    forward(prime, &mut fa, &forward_table);
    forward(prime, &mut fb, &forward_table);
    for (x, &y) in fa.iter_mut().zip(&fb) {
        *x = prime.mont(*x, y);
    }
    inverse(prime, &mut fa, &inverse_table);
    fa
}

/// The product of `a` and `b` as `a.len() + b.len()` limbs, or why the transform cannot do it.
pub fn try_mul(a: &[u32], b: &[u32]) -> Result<Vec<u32>, String> {
    let width = a.len() + b.len();
    if a.is_empty() || b.is_empty() {
        return Ok(vec![0; width]);
    }
    check_len(a.len(), b.len())?;
    let conv = width - 1;
    let n = conv.next_power_of_two().max(2);
    let log2n = n.trailing_zeros();
    let garner = Garner::new();
    let scaled: Vec<Vec<u32>> = PRIMES
        .iter()
        .map(|prime| {
            let k = prime.scale(log2n);
            let mut r = residues(prime, a, b, n);
            for x in &mut r {
                *x = prime.mont(*x, k);
            }
            r
        })
        .collect();
    // Each coefficient is a 3-word number at its limb position; add them with 64-bit accumulators
    // (three words of at most 2^32 each plus a carry stay below 2^64), then carry once.
    let mut acc = vec![0u64; width + 2];
    for j in 0..conv {
        let x = garner.combine([scaled[0][j], scaled[1][j], scaled[2][j]]);
        acc[j] += u64::from(x[0]);
        acc[j + 1] += u64::from(x[1]);
        acc[j + 2] += u64::from(x[2]);
    }
    let mut out = Vec::with_capacity(width);
    let mut carry = 0u64;
    for &s in acc.iter().take(width) {
        let t = s + carry;
        out.push(t as u32);
        carry = t >> 32;
    }
    debug_assert!(carry == 0 && acc[width..].iter().all(|&s| s == 0));
    Ok(out)
}
