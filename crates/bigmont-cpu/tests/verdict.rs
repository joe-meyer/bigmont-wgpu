//! The CPU backend's answers as the library's primality `Verdict`.

use bigmont_cpu::{Checked, fermat_base2, fermat_base2_gec};
use megamath::primality::Verdict;
use num_bigint::BigUint;

#[test]
fn a_checked_cpu_run_converts_to_the_library_verdict() {
    assert_eq!(Verdict::from(Checked::Composite), Verdict::Composite);
    assert_eq!(Verdict::from(Checked::Prp), Verdict::ProbablePrime);
    assert_eq!(Verdict::from(Checked::Alarm), Verdict::Retest);
}

#[test]
fn the_plain_and_checked_cpu_paths_agree_through_verdict() {
    for n in [3u32, 5, 9, 341, 561, 65_537, 65_539] {
        let n = BigUint::from(n);
        assert_eq!(
            Verdict::from_prp(fermat_base2(&n)),
            Verdict::from(fermat_base2_gec(&n)),
            "{n}"
        );
    }
}
