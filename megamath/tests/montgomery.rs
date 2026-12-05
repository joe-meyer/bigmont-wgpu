//! The Montgomery host helpers (`megamath::arith::montgomery`): packing, the Montgomery factors and
//! the Gerbicz block constants, checked against plain big-integer arithmetic. (Moved from the
//! oracle's tests when the production helpers moved into the library.)

use megamath::arith::montgomery::*;
use megamath_support::{XorShift64, gec_window_sum, random_bits, random_odd_modulus};
use num_bigint::BigUint;
use num_traits::One;

#[test]
fn pack_unpack_roundtrip() {
    let mut rng = XorShift64::new(1);
    for bits in [1, 13, 14, 31, 32, 33, 1000, 2029, 2080] {
        let x = random_bits(&mut rng, bits);
        let limbs = pack_limbs(&x);
        assert_eq!(limbs.len(), LIMBS);
        assert!(limbs.iter().all(|&l| l <= LIMB_MASK));
        assert_eq!(unpack_limbs(&limbs), x, "bits={bits}");
    }
}

#[test]
fn unpack_accepts_unnormalized_limbs() {
    // 2 * 2^13 + 5 written as limbs [5 + 2^13 * 2, 0] must equal limbs [5, 2].
    assert_eq!(unpack_limbs(&[5 + (2 << 13), 0]), unpack_limbs(&[5, 2]));
    assert_eq!(
        unpack_limbs(&[0xffff_ffff, 0xffff_ffff]),
        (BigUint::from(0xffff_ffffu32) * ((BigUint::one() << 13) + 1u32))
    );
}

#[test]
fn neg_inv_limb_property() {
    let mut rng = XorShift64::new(3);
    for _ in 0..50 {
        let n = random_odd_modulus(&mut rng, 2029);
        let n0 = n.to_u32_digits()[0] & LIMB_MASK;
        let ninv = neg_inv_limb(&n);
        assert!(ninv <= LIMB_MASK);
        assert_eq!(
            (n0 * ninv + 1) & LIMB_MASK,
            0,
            "n * ninv must be -1 mod 2^13"
        );
    }
}

#[test]
fn limbs_for_bits_covers_the_ladder_invariant() {
    assert_eq!(limbs_for_bits(2029), 157);
    assert_eq!(limbs_for_bits(1024), 80);
    for bits in [64u32, 127, 521, 1019, 2029, 3000] {
        let r = BigUint::one() << (13 * limbs_for_bits(bits) as u32);
        let n_max = (BigUint::one() << bits) - 1u32;
        assert!(r > &n_max * 16u32, "R must exceed 16n at {bits} bits");
    }
}

#[test]
fn pack_unpack_round_trip_at_other_limb_counts() {
    let mut rng = XorShift64::new(11);
    for limbs in [8usize, 40, 80, 96, 157] {
        let x = random_bits(&mut rng, (limbs as u32) * 13 - 1);
        let packed = pack_limbs_n(&x, limbs);
        assert_eq!(packed.len(), limbs);
        assert!(packed.iter().all(|&l| l <= LIMB_MASK));
        assert_eq!(unpack_limbs(&packed), x);
    }
}

#[test]
fn pack_unpack_u32_limbs_round_trip() {
    let mut rng = XorShift64::new(23);
    for (bits, limbs) in [
        (1u32, 1usize),
        (32, 1),
        (33, 2),
        (64, 3),
        (258, 9),
        (1056, 33),
    ] {
        let x = random_bits(&mut rng, bits);
        let packed = pack_u32_limbs(&x, limbs);
        assert_eq!(packed.len(), limbs);
        assert_eq!(unpack_u32_limbs(&packed), x, "bits={bits}");
    }
    assert_eq!(
        pack_u32_limbs(&BigUint::from(0x1_0000_0002u64), 3),
        vec![2, 1, 0]
    );
    assert_eq!(
        unpack_u32_limbs(&[0xffff_ffff, 0xffff_ffff]),
        BigUint::from(u64::MAX)
    );
    assert_eq!(unpack_u32_limbs(&[]), BigUint::from(0u32));
}

#[test]
#[should_panic]
fn pack_u32_limbs_rejects_values_that_do_not_fit() {
    pack_u32_limbs(&(BigUint::one() << 64u32), 2);
}

#[test]
fn neg_inv_u32_property() {
    let mut rng = XorShift64::new(24);
    for _ in 0..50 {
        let n = random_odd_modulus(&mut rng, 300);
        let n0 = n.to_u32_digits()[0];
        assert_eq!(
            n0.wrapping_mul(neg_inv_u32(&n)),
            u32::MAX,
            "n * ninv must be -1 mod 2^32"
        );
    }
}

#[test]
fn window_sum_words_matches_the_bigint_form() {
    let mut rng = XorShift64::new(12);
    for (bits, s) in [
        (2u32, 40u32),
        (41, 40),
        (42, 40),
        (81, 40),
        (300, 40),
        (2029, 40),
        (300, 7),
    ] {
        for _ in 0..10 {
            let n = random_odd_modulus(&mut rng, bits);
            let e = &n - 1u32;
            let words = e.to_u32_digits();
            assert_eq!(
                gec_window_sum_words(&words, bits, s),
                gec_window_sum(&e, bits, s),
                "bits {bits} s {s}"
            );
        }
    }
}
