//! The primality problem: "is n a (probable) prime?", and its answer type.
//!
//! Today's method is the base-2 Fermat test, run by [`crate::runner::Runner`] on the GPU and by
//! `bigmont-cpu` on the CPU. Methods move into this module with the executors (phase 1, step 5),
//! and later ones (Miller-Rabin, BPSW) answer with the same [`Verdict`]. Proving methods (Proth,
//! ECPP) will have their own outcome, since they answer a different question.

/// The answer of a probable-prime test for one number.
///
/// More outcomes may be added, so a `match` outside this crate needs a wildcard arm. Treat an
/// unknown outcome like [`Verdict::Retest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Verdict {
    /// `n` is composite. A failed Fermat (or Miller-Rabin) test is a proof, provided the
    /// computation itself was correct: an unchecked run on a faulty device can answer wrongly,
    /// and only a checked run (which answers [`Verdict::Retest`] instead) detects that.
    Composite,
    /// `n` passed the test: a probable prime, not proven.
    ProbablePrime,
    /// The computation's own check (the Gerbicz-Li check or the tail recomputation) failed, so
    /// the result says nothing and `n` must be tested again.
    Retest,
}

impl Verdict {
    /// Whether `n` passed: `true` only for [`Verdict::ProbablePrime`]. Differential tests compare
    /// this, not the full verdict.
    pub fn passes(self) -> bool {
        self == Verdict::ProbablePrime
    }

    /// The verdict of an unchecked test that answered `prp`.
    pub fn from_prp(prp: bool) -> Verdict {
        if prp {
            Verdict::ProbablePrime
        } else {
            Verdict::Composite
        }
    }

    /// The verdict byte of the `bigmont` driver's output files: 0 composite, 1 probable prime,
    /// 2 retest.
    pub fn byte(self) -> u8 {
        match self {
            Verdict::Composite => 0,
            Verdict::ProbablePrime => 1,
            Verdict::Retest => 2,
        }
    }
}

impl From<bigmont_cpu::Checked> for Verdict {
    fn from(c: bigmont_cpu::Checked) -> Verdict {
        match c {
            bigmont_cpu::Checked::Composite => Verdict::Composite,
            bigmont_cpu::Checked::Prp => Verdict::ProbablePrime,
            bigmont_cpu::Checked::Alarm => Verdict::Retest,
        }
    }
}
