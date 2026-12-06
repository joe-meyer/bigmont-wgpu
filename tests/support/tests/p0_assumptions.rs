//! P0: the facts the huge-multiply design rests on, checked independently of the library:
//!
//! - the three NTT primes have the claimed form, are prime, and their stated roots are primitive roots;
//! - the three-prime product covers a 1e8-decimal-digit multiply, and the largest admitted size.

fn mul_mod(a: u64, b: u64, n: u64) -> u64 {
    ((u128::from(a) * u128::from(b)) % u128::from(n)) as u64
}

fn pow_mod(mut b: u64, mut e: u64, n: u64) -> u64 {
    let mut r = 1 % n;
    b %= n;
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod(r, b, n);
        }
        b = mul_mod(b, b, n);
        e >>= 1;
    }
    r
}

fn prime_by_trial_division(n: u64) -> bool {
    n >= 2
        && (2..)
            .take_while(|d| d * d <= n)
            .all(|d| !n.is_multiple_of(d))
}

fn prime_factors(mut n: u64) -> Vec<u64> {
    let mut out = Vec::new();
    let mut d = 2;
    while d * d <= n {
        if n.is_multiple_of(d) {
            out.push(d);
            while n.is_multiple_of(d) {
                n /= d;
            }
        }
        d += 1;
    }
    if n > 1 {
        out.push(n);
    }
    out
}

/// (prime, k, e, primitive root): prime = k * 2^e + 1.
const NTT_PRIMES: [(u64, u64, u32, u64); 3] = [
    (2_013_265_921, 15, 27, 31),
    (1_811_939_329, 27, 26, 13),
    (469_762_049, 7, 26, 3),
];

#[test]
fn the_ntt_primes_have_the_claimed_form_and_primitive_roots() {
    for (p, k, e, g) in NTT_PRIMES {
        assert_eq!(p, k * (1u64 << e) + 1, "{p} is not {k} * 2^{e} + 1");
        assert!(prime_by_trial_division(p), "{p} is not prime");
        for q in prime_factors(p - 1) {
            assert_ne!(
                pow_mod(g, (p - 1) / q, p),
                1,
                "{g} is not a primitive root of {p} (factor {q})"
            );
        }
        assert_eq!(pow_mod(g, p - 1, p), 1);
    }
}

#[test]
fn the_three_prime_product_covers_one_hundred_million_digits() {
    let product: u128 = NTT_PRIMES.iter().map(|&(p, ..)| u128::from(p)).product();
    // 1e8 decimal digits, in 32-bit limbs.
    let bits = (1e8_f64 * std::f64::consts::LOG2_10).ceil() as u128;
    let limbs = bits.div_ceil(32);
    assert_eq!(limbs, 10_381_026, "limb count of 1e8 digits");
    let conv_len = 2 * limbs - 1;
    assert!(
        conv_len <= 1 << 25,
        "convolution length {conv_len} must fit a 2^25 transform"
    );
    let max_coeff = limbs * u128::from(u32::MAX) * u128::from(u32::MAX);
    assert!(
        max_coeff < product,
        "largest product coefficient must be below the prime product"
    );
    // The largest operand the length guard will admit: 2^25 limbs each (convolution length 2^26,
    // the largest transform the two smaller primes support).
    let limbs_max: u128 = 1 << 25;
    assert!(
        limbs_max * u128::from(u32::MAX) * u128::from(u32::MAX) < product,
        "2^25-limb operands must still fit the prime product"
    );
    for (p, _, e, _) in NTT_PRIMES {
        assert!(e >= 26, "{p} supports transforms of at least 2^26");
    }
}
