//! Montgomery arithmetic's host side: the limb schemes' constants, packing numbers into limbs and
//! back, the Montgomery factors `-n^-1`, and the Gerbicz-Li block constants.
//!
//! The 13-bit scheme (`LIMB_BITS`, `pack_limbs*`, `neg_inv_limb`) and the 32-bit scheme
//! (`pack_u32_limbs`, `neg_inv_u32`) are used by the kernels' hosts ([`crate::scheme`],
//! [`crate::executor::gpu::runner`]) and by the CPU backend. The reference arithmetic they are tested against
//! lives in the `megamath-support` test crate, deliberately sharing no code with this module.

use num_bigint::BigUint;

pub mod cpu;

pub const LIMB_BITS: u32 = 13;
pub const LIMB_MASK: u32 = (1 << LIMB_BITS) - 1;

/// Limbs per number: 160 * 13 = 2080 bits.
pub const LIMBS: usize = 160;

/// Montgomery radix is R = 2^R_BITS.
pub const R_BITS: u32 = LIMB_BITS * LIMBS as u32;

/// Limbs needed so that R = 2^(13*limbs) exceeds 16n for every n below 2^bits. The Fermat ladder
/// doubles lazily (no reduction), so values reach 4n before the next squaring, which needs R > 16n.
pub fn limbs_for_bits(bits: u32) -> usize {
    (bits + 4).div_ceil(LIMB_BITS) as usize
}

/// Split x into `limbs` limbs of 13 bits (little-endian), one per u32.
pub fn pack_limbs_n(x: &BigUint, limbs: usize) -> Vec<u32> {
    assert!(
        x.bits() <= u64::from(LIMB_BITS) * limbs as u64,
        "value does not fit in {limbs} limbs"
    );
    let d = x.to_u32_digits();
    (0..limbs)
        .map(|k| {
            let o = LIMB_BITS as usize * k;
            let (w, s) = (o / 32, o % 32);
            let lo = u64::from(d.get(w).copied().unwrap_or(0));
            let hi = u64::from(d.get(w + 1).copied().unwrap_or(0));
            (((lo | (hi << 32)) >> s) as u32) & LIMB_MASK
        })
        .collect()
}

/// Split x into LIMBS limbs of 13 bits (little-endian), one per u32.
pub fn pack_limbs(x: &BigUint) -> Vec<u32> {
    pack_limbs_n(x, LIMBS)
}

/// Inverse of `pack_limbs`; limbs may exceed 13 bits (carries are summed in).
pub fn unpack_limbs(limbs: &[u32]) -> BigUint {
    let mut digits = vec![0u32; (limbs.len() * LIMB_BITS as usize).div_ceil(32) + 3];
    for (k, &v) in limbs.iter().enumerate() {
        let o = LIMB_BITS as usize * k;
        let (w, s) = (o / 32, o % 32);
        let mut carry = u64::from(v) << s;
        let mut i = w;
        while carry != 0 {
            let sum = u64::from(digits[i]) + (carry & 0xffff_ffff);
            digits[i] = sum as u32;
            carry = (carry >> 32) + (sum >> 32);
            i += 1;
        }
    }
    BigUint::new(digits)
}

/// -n^-1 mod 2^13 for odd n (Newton iteration on the low word).
pub fn neg_inv_limb(n: &BigUint) -> u32 {
    let n0 = n.to_u32_digits().first().copied().unwrap_or(0);
    assert!(n0 & 1 == 1, "modulus must be odd");
    let mut inv = n0; // correct to 3 bits
    for _ in 0..4 {
        // 3 -> 6 -> 12 -> 24 -> 48 correct bits
        inv = inv.wrapping_mul(2u32.wrapping_sub(n0.wrapping_mul(inv)));
    }
    inv.wrapping_neg() & LIMB_MASK
}

/// -n^-1 mod 2^32 for odd n: the Montgomery factor for 32-bit limbs.
pub fn neg_inv_u32(n: &BigUint) -> u32 {
    let n0 = n.to_u32_digits().first().copied().unwrap_or(0);
    assert!(n0 & 1 == 1, "modulus must be odd");
    let mut inv = n0; // correct to 3 bits
    for _ in 0..4 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(n0.wrapping_mul(inv)));
    }
    inv.wrapping_neg()
}

/// Split x into `limbs` 32-bit limbs (little-endian).
pub fn pack_u32_limbs(x: &BigUint, limbs: usize) -> Vec<u32> {
    assert!(
        x.bits() <= 32 * limbs as u64,
        "value does not fit in {limbs} 32-bit limbs"
    );
    let mut d = x.to_u32_digits();
    d.resize(limbs, 0);
    d
}

/// Inverse of `pack_u32_limbs`.
pub fn unpack_u32_limbs(limbs: &[u32]) -> BigUint {
    BigUint::new(limbs.to_vec())
}

/// Gerbicz block size in ladder iterations: the CUDA driver's `w * J = 5 * 8`.
pub const GEC_BLOCK: u32 = 40;

/// Full Gerbicz blocks of `s` iterations in a ladder of `bits - 1` iterations.
pub fn gec_blocks(bits: u32, s: u32) -> u32 {
    (bits - 1) / s
}

/// `s` bits of the little-endian word array starting at bit `lo` (zero beyond its end).
fn bits_at(words: &[u32], lo: u32, width: u32) -> u64 {
    let (mut v, mut got) = (0u64, 0u32);
    while got < width {
        let pos = lo + got;
        let (w, off) = ((pos / 32) as usize, pos % 32);
        let take = (32 - off).min(width - got);
        let word = u64::from(words.get(w).copied().unwrap_or(0));
        v |= ((word >> off) & ((1u64 << take) - 1)) << got;
        got += take;
    }
    v
}

/// The window sum over the little-endian u32 words of `e` (no big-integer shifts); tested against
/// the big-integer form, `megamath_support::gec_window_sum`.
pub fn gec_window_sum_words(e_words: &[u32], bits: u32, s: u32) -> u64 {
    assert!((1..=48).contains(&s), "block size must be 1..=48");
    (1..=gec_blocks(bits, s)).fold(0u64, |acc, j| {
        acc.checked_add(bits_at(e_words, bits - 1 - j * s, s))
            .expect("window sum overflows 64 bits")
    })
}
