use megamath::primality::Verdict;
use num_bigint::BigUint;

#[test]
fn only_a_probable_prime_passes() {
    assert!(Verdict::ProbablePrime.passes());
    assert!(!Verdict::Composite.passes());
    assert!(!Verdict::Retest.passes(), "a retest is never a pass");
}

#[test]
fn bytes_are_the_drivers_verdict_codes() {
    assert_eq!(Verdict::Composite.byte(), 0);
    assert_eq!(Verdict::ProbablePrime.byte(), 1);
    assert_eq!(Verdict::Retest.byte(), 2);
}

#[test]
fn from_prp_and_from_checked_map_onto_the_same_outcomes() {
    assert_eq!(Verdict::from_prp(true), Verdict::ProbablePrime);
    assert_eq!(Verdict::from_prp(false), Verdict::Composite);
    assert_eq!(
        Verdict::from(bigmont_cpu::Checked::Composite),
        Verdict::Composite
    );
    assert_eq!(
        Verdict::from(bigmont_cpu::Checked::Prp),
        Verdict::ProbablePrime
    );
    assert_eq!(Verdict::from(bigmont_cpu::Checked::Alarm), Verdict::Retest);
    // And on real numbers: the plain and checked CPU paths agree through Verdict.
    for n in [3u32, 5, 9, 341, 561, 65_537, 65_539] {
        let n = BigUint::from(n);
        assert_eq!(
            Verdict::from_prp(bigmont_cpu::fermat_base2(&n)),
            Verdict::from(bigmont_cpu::fermat_base2_gec(&n)),
            "{n}"
        );
    }
}
