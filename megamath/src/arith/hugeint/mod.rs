//! Integers of any size: sign-magnitude [`HugeInt`] and the multiply that scales to a hundred million
//! decimal digits.
//!
//! The limb-level functions work on little-endian `u32` limbs like [`limbs`] (the schoolbook functions, shared with the generated per-thread kernels), and are the CPU
//! reference and fallback for the GPU multiply ([`crate::executor::gpu::hugemul`]):
//!
//! - [`mul_limbs`] picks by size: schoolbook ([`limbs::mul`]), [`karatsuba::mul`], then the
//!   three-prime number-theoretic transform [`ntt::try_mul`]. The crossovers are [`Thresholds`].
//! - [`HugeInt`] is the owned value, with conversions from and to `u32`, `u64`, `i64`, limb slices,
//!   `BigUint` and `BigInt`, and `*` through the same ladder.

pub mod karatsuba;
pub mod limbs;
pub mod ntt;

use num_bigint::{BigInt, BigUint, Sign};
use std::ops::{Mul, Neg};

/// Where [`mul_limbs`] and [`crate::executor::gpu::hugemul::HugeMul::mul_auto_async`] change method,
/// in limbs of the shorter operand.
///
/// Below `karatsuba` the CPU uses schoolbook; from `karatsuba` up Karatsuba (which also uses it as
/// its recursion cut-off); from `ntt` up the number-theoretic transform; and `mul_auto_async` uses
/// the GPU from `gpu` up. The defaults come from `examples/hugemul_probe.rs`, run in release on an
/// AMD Ryzen 7 5800X (one thread) and an AMD Radeon RX 6700 XT (Vulkan): Karatsuba with cut-off 64
/// beat 32 and 128 at every size from 128 limbs; the transform first beat it at 8,192 limbs; and the
/// GPU, which has about 2 ms of fixed cost per call, first beat the best CPU method at 8,192 limbs
/// (2.8 ms against 6.9 ms) and was 54 times faster at 1,048,576 limbs. Another machine's crossovers
/// differ: rerun the probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Thresholds {
    /// First size that uses Karatsuba (and its recursion cut-off).
    pub karatsuba: usize,
    /// First size that uses the CPU number-theoretic transform.
    pub ntt: usize,
    /// First size that uses the GPU, where one is offered.
    pub gpu: usize,
}

impl Default for Thresholds {
    fn default() -> Self {
        Thresholds {
            karatsuba: 64,
            ntt: 8192,
            gpu: 8192,
        }
    }
}

/// The product of two limb slices as `a.len() + b.len()` limbs (leading zero limbs kept), by the
/// method [`Thresholds`] chooses for their sizes.
pub fn mul_limbs(a: &[u32], b: &[u32], thresholds: &Thresholds) -> Vec<u32> {
    let shorter = a.len().min(b.len());
    if shorter >= thresholds.ntt
        && let Ok(product) = ntt::try_mul(a, b)
    {
        return product;
    }
    if shorter >= thresholds.karatsuba {
        return karatsuba::mul(a, b, thresholds.karatsuba);
    }
    limbs::mul(a, b)
}

/// The product of two integers given as anything that converts to a [`HugeInt`] (`u32`, `u64`, `i64`,
/// limb slices and vectors, `BigUint`, `BigInt`), by the default ladder.
pub fn mul(a: impl Into<HugeInt>, b: impl Into<HugeInt>) -> HugeInt {
    let (a, b): (HugeInt, HugeInt) = (a.into(), b.into());
    a.mul_with(&b, &Thresholds::default())
}

/// An integer of any size and sign, as a sign and a magnitude of little-endian `u32` limbs.
///
/// The magnitude has no leading zero limbs, and zero is never negative, so equal values compare
/// equal. `*` multiplies with the default [`Thresholds`]; use [`HugeInt::mul_with`] for others, or
/// [`crate::executor::gpu::hugemul::HugeMul`] to run the multiply on a GPU.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct HugeInt {
    negative: bool,
    magnitude: Vec<u32>,
}

fn trimmed(mut limbs: Vec<u32>) -> Vec<u32> {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
    limbs
}

impl HugeInt {
    /// Zero.
    pub fn zero() -> HugeInt {
        HugeInt::default()
    }

    /// The non-negative value of `limbs` (little-endian), leading zero limbs dropped.
    pub fn from_limbs(limbs: impl Into<Vec<u32>>) -> HugeInt {
        HugeInt {
            negative: false,
            magnitude: trimmed(limbs.into()),
        }
    }

    /// The value of `limbs` read as two's complement at their own width (the top bit of the top
    /// limb is the sign), the convention of [`limbs::smul`]. An empty slice is zero.
    pub fn from_twos_complement(limbs: &[u32]) -> HugeInt {
        let negative = limbs.last().is_some_and(|t| t & 0x8000_0000 != 0);
        if !negative {
            return HugeInt::from_limbs(limbs);
        }
        let mut magnitude = limbs::neg(limbs);
        magnitude = trimmed(magnitude);
        HugeInt {
            negative: true,
            magnitude,
        }
    }

    /// The value as two's complement in exactly `width` limbs, or `None` when it does not fit
    /// (the range is `-2^(32 width - 1)` up to `2^(32 width - 1) - 1`).
    pub fn to_twos_complement(&self, width: usize) -> Option<Vec<u32>> {
        if self.magnitude.len() > width {
            return None;
        }
        let mut limbs = self.magnitude.clone();
        limbs.resize(width, 0);
        if limbs.last().is_some_and(|t| t & 0x8000_0000 != 0) {
            // Only -2^(32 width - 1) has a magnitude with the top bit set.
            let is_minimum = self.negative
                && limbs[width - 1] == 0x8000_0000
                && limbs[..width - 1].iter().all(|&l| l == 0);
            if !is_minimum {
                return None;
            }
        }
        Some(if self.negative {
            limbs::neg(&limbs)
        } else {
            limbs
        })
    }

    /// The magnitude's limbs, little-endian, without leading zero limbs (empty for zero).
    pub fn magnitude(&self) -> &[u32] {
        &self.magnitude
    }

    /// Whether the value is below zero.
    pub fn is_negative(&self) -> bool {
        self.negative
    }

    /// Whether the value is zero.
    pub fn is_zero(&self) -> bool {
        self.magnitude.is_empty()
    }

    /// The number of bits of the magnitude (0 for zero).
    pub fn bit_len(&self) -> u64 {
        match self.magnitude.last() {
            None => 0,
            Some(top) => {
                32 * (self.magnitude.len() as u64 - 1) + u64::from(32 - top.leading_zeros())
            }
        }
    }

    /// The product, by the ladder `thresholds` describes.
    pub fn mul_with(&self, other: &HugeInt, thresholds: &Thresholds) -> HugeInt {
        if self.is_zero() || other.is_zero() {
            return HugeInt::zero();
        }
        HugeInt {
            negative: self.negative != other.negative,
            magnitude: trimmed(mul_limbs(&self.magnitude, &other.magnitude, thresholds)),
        }
    }

    pub(crate) fn from_product(negative: bool, magnitude: Vec<u32>) -> HugeInt {
        let magnitude = trimmed(magnitude);
        HugeInt {
            negative: negative && !magnitude.is_empty(),
            magnitude,
        }
    }
}

impl From<u32> for HugeInt {
    fn from(v: u32) -> HugeInt {
        HugeInt::from_limbs(vec![v])
    }
}

impl From<u64> for HugeInt {
    fn from(v: u64) -> HugeInt {
        HugeInt::from_limbs(vec![v as u32, (v >> 32) as u32])
    }
}

impl From<i64> for HugeInt {
    fn from(v: i64) -> HugeInt {
        let m = HugeInt::from(v.unsigned_abs());
        HugeInt::from_product(v < 0, m.magnitude)
    }
}

impl From<&[u32]> for HugeInt {
    fn from(limbs: &[u32]) -> HugeInt {
        HugeInt::from_limbs(limbs)
    }
}

impl From<Vec<u32>> for HugeInt {
    fn from(limbs: Vec<u32>) -> HugeInt {
        HugeInt::from_limbs(limbs)
    }
}

impl From<&BigUint> for HugeInt {
    fn from(v: &BigUint) -> HugeInt {
        HugeInt::from_limbs(v.to_u32_digits())
    }
}

impl From<BigUint> for HugeInt {
    fn from(v: BigUint) -> HugeInt {
        HugeInt::from_limbs(v.to_u32_digits())
    }
}

impl From<&BigInt> for HugeInt {
    fn from(v: &BigInt) -> HugeInt {
        let (sign, digits) = v.to_u32_digits();
        HugeInt::from_product(sign == Sign::Minus, digits)
    }
}

impl From<BigInt> for HugeInt {
    fn from(v: BigInt) -> HugeInt {
        HugeInt::from(&v)
    }
}

impl From<&HugeInt> for BigInt {
    fn from(v: &HugeInt) -> BigInt {
        let sign = if v.is_zero() {
            Sign::NoSign
        } else if v.negative {
            Sign::Minus
        } else {
            Sign::Plus
        };
        BigInt::from_slice(sign, &v.magnitude)
    }
}

impl From<HugeInt> for BigInt {
    fn from(v: HugeInt) -> BigInt {
        BigInt::from(&v)
    }
}

impl Neg for HugeInt {
    type Output = HugeInt;
    fn neg(self) -> HugeInt {
        HugeInt::from_product(!self.negative, self.magnitude)
    }
}

impl Mul for &HugeInt {
    type Output = HugeInt;
    fn mul(self, rhs: &HugeInt) -> HugeInt {
        self.mul_with(rhs, &Thresholds::default())
    }
}

impl Mul for HugeInt {
    type Output = HugeInt;
    fn mul(self, rhs: HugeInt) -> HugeInt {
        &self * &rhs
    }
}

impl Mul<u32> for &HugeInt {
    type Output = HugeInt;
    fn mul(self, rhs: u32) -> HugeInt {
        self * &HugeInt::from(rhs)
    }
}

#[cfg(test)]
mod tests;
