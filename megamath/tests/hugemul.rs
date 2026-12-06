//! The GPU huge multiply against `num-bigint`, the CPU transform and the residue checks.

mod common;
use megamath::arith::hugeint::ntt;
use megamath::executor::gpu::Gpu;
use megamath::executor::gpu::hugemul::HugeMul;
use megamath::kernel::multiply::requires;
use megamath::scheme::Caps;
use megamath_support::XorShift64;
use num_bigint::BigUint;

fn open(what: &str) -> Option<(Gpu, HugeMul)> {
    let gpu = common::open_gpu_caps(&format!("huge multiply {what}"), requires())?;
    let mul = pollster::block_on(HugeMul::new_async(&gpu)).expect("compile the stages");
    Some((gpu, mul))
}

/// Operands that stress carries (all ones, a lone top bit, alternating words) and random ones.
fn operand(rng: &mut XorShift64, limbs: usize, kind: usize) -> Vec<u32> {
    match kind % 6 {
        0 => vec![u32::MAX; limbs],
        1 => {
            let mut v = vec![0; limbs];
            v[limbs - 1] = 0x8000_0000;
            v
        }
        2 => (0..limbs)
            .map(|i| if i % 2 == 0 { u32::MAX } else { 0 })
            .collect(),
        3 => {
            let mut v = vec![0; limbs];
            v[0] = 1;
            v
        }
        _ => (0..limbs).map(|_| rng.next_u64() as u32).collect(),
    }
}

fn expected(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut d = (BigUint::from_slice(a) * BigUint::from_slice(b)).to_u32_digits();
    d.resize(a.len() + b.len(), 0);
    d
}

fn check(gpu: &Gpu, mul: &HugeMul, a: &[u32], b: &[u32], what: &str) {
    let got = pollster::block_on(mul.mul_limbs_async(gpu, a, b)).expect("mul_limbs");
    let want = expected(a, b);
    if got != want {
        let at = got.iter().zip(&want).position(|(g, w)| g != w);
        panic!(
            "{what}: {}x{} limbs differ from num-bigint (lengths {} / {}, first difference at {at:?})",
            a.len(),
            b.len(),
            got.len(),
            want.len()
        );
    }
}

#[test]
fn products_match_num_bigint_at_every_boundary_size() {
    let Some((gpu, mul)) = open("boundaries") else {
        return;
    };
    let mut rng = XorShift64::new(31);
    let mut pairs = vec![
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
        (1, 300),
        (300, 1),
        (3, 5),
        (16, 16),
        (31, 33),
        (100, 3),
        (999, 1000),
        (4096, 5000),
    ];
    // Convolution lengths straddling every power of two (the transform length changes there).
    for k in 2..=12 {
        let n = 1usize << k;
        pairs.push((n / 2, n / 2 + 1)); // conv = n
        pairs.push((n / 2, n / 2 + 2)); // conv = n + 1
        pairs.push((n / 2 + 1, n / 2 + 1)); // conv = n + 1
        pairs.push((n / 2, n / 2)); // conv = n - 1
    }
    for (a, b) in pairs {
        for kind in [0, 1, 2, 3, 4, 5] {
            let (x, y) = (operand(&mut rng, a, kind), operand(&mut rng, b, kind + 1));
            check(&gpu, &mul, &x, &y, &format!("kind {kind}"));
        }
    }
}

#[test]
fn a_chain_of_carries_through_all_ones_is_exact() {
    // (2^k - 1)^2 = 2^2k - 2^(k+1) + 1: a long run of 0xFFFFFFFF words that a carry must cross.
    let Some((gpu, mul)) = open("all-ones carries") else {
        return;
    };
    for limbs in [1usize, 2, 63, 64, 65, 4095, 4096, 4097, 100_000] {
        let x = vec![u32::MAX; limbs];
        check(&gpu, &mul, &x, &x, "all ones squared");
        let mut y = vec![0u32; limbs];
        y[0] = 1;
        check(&gpu, &mul, &x, &y, "all ones times one");
    }
}

#[test]
fn zero_operands_give_zero_products_of_the_right_width() {
    let Some((gpu, mul)) = open("zero") else {
        return;
    };
    let got = pollster::block_on(mul.mul_limbs_async(&gpu, &[0, 0, 0], &[5, 6])).unwrap();
    assert_eq!(got, vec![0; 5]);
    let got = pollster::block_on(mul.mul_limbs_async(&gpu, &[], &[5, 6])).unwrap();
    assert_eq!(got, vec![0; 2]);
}

#[test]
fn the_gpu_agrees_with_the_cpu_transform_on_mid_sized_operands() {
    let Some((gpu, mul)) = open("cpu twin") else {
        return;
    };
    let mut rng = XorShift64::new(32);
    for (a, b) in [(20_000usize, 17_000usize), (65_536, 65_536), (1, 70_000)] {
        let (x, y) = (operand(&mut rng, a, 4), operand(&mut rng, b, 4));
        let got = pollster::block_on(mul.mul_limbs_async(&gpu, &x, &y)).unwrap();
        assert_eq!(got, ntt::try_mul(&x, &y).unwrap(), "{a}x{b}");
    }
}

#[test]
fn a_million_decimal_digits_matches_num_bigint() {
    // 1e6 digits = 103,810 limbs per operand.
    let Some((gpu, mul)) = open("1e6 digits") else {
        return;
    };
    let mut rng = XorShift64::new(33);
    let limbs = 103_810;
    let (x, y) = (operand(&mut rng, limbs, 4), operand(&mut rng, limbs, 4));
    check(&gpu, &mul, &x, &y, "random 1e6 digits");
    let ones = vec![u32::MAX; limbs];
    check(&gpu, &mul, &ones, &ones, "all-ones 1e6 digits");
}

#[test]
fn a_product_longer_than_the_device_can_transform_is_refused_with_the_limit() {
    let Some((gpu, mul)) = open("limit") else {
        return;
    };
    let max = HugeMul::max_product_limbs(&gpu);
    assert!(max.is_power_of_two() && max >= 1 << 20, "{max}");
    let half = max / 2 + 2;
    let x = vec![1u32; half];
    let err = pollster::block_on(mul.mul_limbs_async(&gpu, &x, &x)).unwrap_err();
    assert!(err.contains(&max.to_string()), "{err}");
}

#[test]
fn a_device_without_int64_is_refused_with_a_reason() {
    // Only meaningful on an adapter that lacks SHADER_INT64 (for instance DX12 on the AMD card the
    // project is developed on, MEGAMATH_BACKEND=Dx12); elsewhere there is nothing to refuse.
    let Some(gpu) = common::open_gpu_caps("huge multiply refusal", Caps::default()) else {
        return;
    };
    if gpu.has_int64 {
        eprintln!("adapter has SHADER_INT64: nothing to refuse");
        return;
    }
    let err = pollster::block_on(HugeMul::new_async(&gpu))
        .err()
        .expect("must refuse");
    assert!(err.contains("int64"), "{err}");
}

/// Residue of the limbs modulo `m` (`m` below 2^64): `sum limb_i 2^(32 i) mod m`.
fn residue(limbs: &[u32], m: u64) -> u64 {
    let m128 = u128::from(m);
    let base = (1u128 << 32) % m128;
    let mut acc = 0u128;
    for &l in limbs.iter().rev() {
        acc = (acc * base + u128::from(l)) % m128;
    }
    acc as u64
}

/// `a * b` is checked modulo `m` (below 2^64 + 1) from the residues of its factors.
fn residues_agree(x: &[u32], y: &[u32], product: &[u32], what: &str) {
    for m in [
        u64::MAX,
        2_305_843_009_213_693_951, // 2^61 - 1
        2_305_843_009_213_693_921,
        1_000_000_000_000_000_003,
    ] {
        let want = (u128::from(residue(x, m)) * u128::from(residue(y, m)) % u128::from(m)) as u64;
        assert_eq!(residue(product, m), want, "{what}: residue mod {m}");
    }
    // Modulo 2^64 + 1, which does not fit u64, with u128 arithmetic.
    let m = (1u128 << 64) + 1;
    let res = |l: &[u32]| {
        let base = (1u128 << 32) % m;
        let mut acc = 0u128;
        for &w in l.iter().rev() {
            // acc <= 2^64 and base < 2^32, so acc * base + w stays below 2^97.
            acc = (acc * base + u128::from(w)) % m;
        }
        acc
    };
    // Both residues are at most 2^64, so the product is below 2^128 except in the one case 2^64 * 2^64.
    let want = res(x).checked_mul(res(y)).expect("residues of 2^64 each") % m;
    assert_eq!(res(product), want, "{what}: residue mod 2^64 + 1");
}

/// The manual large runs. `num-bigint` is too slow at this size, so each product is checked by
/// residues: `(a mod m)(b mod m) = (a b) mod m` for 2^64 - 1, 2^64 + 1, 2^61 - 1 and two more moduli.
/// A wrong product would have to agree with the right one modulo all five, which a faulty carry or
/// reconstruction does not do by accident. Cases: random operands of 1e8 decimal digits (10,381,026
/// limbs); all-ones operands of that size (the longest carry chains); all-ones operands of 2^24 limbs,
/// the largest the 128 MiB binding admits, whose coefficients reach 2^88 (the three primes' product
/// is about 2^90.47).
///
/// Run: `cargo test -p megamath --test hugemul --release -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "manual: allocates about 1 GiB of device memory and takes seconds"]
fn a_hundred_million_digits_checks_by_residues() {
    let Some((gpu, mul)) = open("1e8 digits") else {
        return;
    };
    let mut rng = XorShift64::new(34);
    let cases: [(&str, usize, usize); 3] = [
        ("random 1e8 digits", 10_381_026, 4),
        ("all ones, 1e8 digits", 10_381_026, 0),
        ("all ones, 2^24 limbs each", 1 << 24, 0),
    ];
    for (what, limbs, kind) in cases {
        let (x, y) = (
            operand(&mut rng, limbs, kind),
            operand(&mut rng, limbs, kind),
        );
        let started = std::time::Instant::now();
        let product = pollster::block_on(mul.mul_limbs_async(&gpu, &x, &y)).expect(what);
        eprintln!("{what}: {:.3} s", started.elapsed().as_secs_f64());
        assert_eq!(product.len(), 2 * limbs, "{what}");
        residues_agree(&x, &y, &product, what);
    }
}

#[test]
fn the_front_door_accepts_every_kind_of_operand_and_keeps_the_sign() {
    use num_bigint::BigInt;
    let Some((gpu, mul)) = open("front door") else {
        return;
    };
    let mut rng = XorShift64::new(35);
    let x = BigInt::from(BigUint::from_slice(&operand(&mut rng, 3000, 4)));
    let y = -BigInt::from(BigUint::from_slice(&operand(&mut rng, 2000, 4)));
    let got = pollster::block_on(mul.mul_async(&gpu, &x, &y)).unwrap();
    assert!(got.is_negative());
    assert_eq!(BigInt::from(&got), &x * &y);
    // Small and mixed operand types, and a zero (never negative).
    let got = pollster::block_on(mul.mul_async(&gpu, 6u32, -7i64)).unwrap();
    assert_eq!(BigInt::from(&got), BigInt::from(-42));
    let got = pollster::block_on(mul.mul_async(&gpu, -5i64, 0u32)).unwrap();
    assert!(got.is_zero() && !got.is_negative());
}

#[test]
fn the_automatic_choice_agrees_on_both_sides_of_every_threshold() {
    use megamath::arith::hugeint::{HugeInt, Thresholds};
    let Some((gpu, mul)) = open("automatic choice") else {
        return;
    };
    let mut rng = XorShift64::new(36);
    let thresholds = Thresholds {
        karatsuba: 64,
        ntt: 512,
        gpu: 1000,
    };
    for (a, b) in [
        (5usize, 5usize),
        (63, 64),
        (64, 64),
        (511, 600),
        (512, 512),
        (999, 2000),
        (1000, 1000),
        (1001, 5000),
        (5000, 40),
    ] {
        let (x, y) = (operand(&mut rng, a, 4), operand(&mut rng, b, 4));
        let want = HugeInt::from(BigUint::from_slice(&x) * BigUint::from_slice(&y));
        let got =
            pollster::block_on(mul.mul_auto_async(&gpu, x.as_slice(), y.as_slice(), &thresholds))
                .unwrap();
        assert_eq!(got, want, "{a}x{b}");
    }
}
