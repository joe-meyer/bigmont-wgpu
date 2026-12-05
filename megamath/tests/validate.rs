use megamath::kernel::{KernelConfig, Variant};
use megamath::scheme::LimbScheme;
use megamath::validate::{self, KnownAnswers, MIN_SELF_TEST_BITS};

mod common;

#[test]
fn known_answers_refuse_lengths_below_the_minimum_instead_of_searching_forever() {
    for bits in [2u32, 8, MIN_SELF_TEST_BITS - 1] {
        let err = KnownAnswers::for_bits(bits).expect_err("must be refused");
        assert!(err.contains("at least 32-bit"), "{bits}: {err}");
    }
    assert_eq!(
        KnownAnswers::for_bits(MIN_SELF_TEST_BITS).unwrap().bits(),
        32
    );
}

#[test]
fn known_answers_are_deterministic_correct_and_not_vacuous() {
    for bits in [64u32, 1019] {
        let a = KnownAnswers::for_bits(bits).unwrap();
        let b = KnownAnswers::for_bits(bits).unwrap();
        assert_eq!(a.numbers(), b.numbers(), "{bits}: same seed, same numbers");
        assert_eq!(a.numbers().len(), a.expected().len());
        for (n, &want) in a.numbers().iter().zip(a.expected()) {
            assert_eq!(
                n.bits(),
                u64::from(bits),
                "{bits}: every number has exactly {bits} bits"
            );
            assert_eq!(megamath_support::fermat_base2(n), want, "{bits}: {n}");
        }
        assert!(
            a.expected().iter().any(|&v| v),
            "{bits}: has probable primes"
        );
        assert!(a.expected().iter().any(|&v| !v), "{bits}: has composites");
    }
}

#[test]
fn self_test_accepts_a_good_config_and_names_it_when_rejecting_a_bad_one() {
    let cfg = KernelConfig::for_bits_scheme(LimbScheme::Limb13, 1019, 8, 64, Variant::Unrolled);
    let Some(gpu) = common::open_gpu(cfg) else {
        return;
    };
    let answers = KnownAnswers::for_bits(1019).unwrap();
    pollster::block_on(validate::self_test_with(&gpu, cfg, &answers))
        .unwrap_or_else(|e| panic!("{e}"));
    pollster::block_on(validate::self_test(&gpu, cfg, 1019)).unwrap_or_else(|e| panic!("{e}"));
    // A kernel built for 254-bit numbers cannot hold 1,019-bit ones.
    let small = KernelConfig::for_bits_scheme(LimbScheme::Limb13, 254, 8, 64, Variant::Unrolled);
    let err = pollster::block_on(validate::self_test_with(&gpu, small, &answers))
        .expect_err("too few limbs");
    assert!(err.starts_with(&format!("{small:?}: ")), "{err}");
    assert!(err.contains("too few"), "{err}");
}
