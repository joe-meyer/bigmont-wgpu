use megamath::primality::Verdict;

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
fn from_prp_maps_a_bool_onto_the_outcomes() {
    assert_eq!(Verdict::from_prp(true), Verdict::ProbablePrime);
    assert_eq!(Verdict::from_prp(false), Verdict::Composite);
}
