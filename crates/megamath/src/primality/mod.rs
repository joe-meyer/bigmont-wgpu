//! The primality problem: "is n a (probable) prime?", and its answer type.
//!
//! A method implements [`PrimalityTest`]. Today's is the base-2 [`Fermat`] test, on the CPU
//! ([`crate::executor::cpu`]) or the GPU ([`crate::executor::gpu::runner::Runner`]); later ones
//! (Miller-Rabin, BPSW) answer with the same [`Verdict`], and [`AnyPrimalityTest`] is the closed set
//! of them for code that does not care which. Proving methods (Proth, ECPP) will have their own
//! outcome, since they answer a different question.

mod fermat;

pub use fermat::{AnyPrimalityTest, Fermat};

use crate::schedule::RetireRule;

use crate::error::Error;
use num_bigint::BigUint;

/// A probable-prime test: a method of the primality problem, on some executor.
///
/// `verdicts` answers one [`Verdict`] per number, in order, for a whole batch (the executor
/// boundary is crossed once per batch, never per operation). A method is stateful (`&mut self`):
/// the GPU methods keep their compiled kernels and buffers between calls.
///
/// The futures are not `Send`: a browser's GPU handles are not, and the trait serves both.
#[allow(async_fn_in_trait)]
pub trait PrimalityTest {
    /// The verdicts of `ns`, in the order of `ns`. `Err` classifies what failed ([`Error`]): a
    /// device failure means open a new device, an invalid number means fix the input.
    async fn verdicts(&mut self, ns: &[BigUint]) -> Result<Vec<Verdict>, Error>;
}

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

/// The primality problem's [`RetireRule`]: a group of candidates (the numbers of one `k`) is finished
/// at its first [`Verdict::ProbablePrime`] or [`Verdict::Retest`] (a retest has to be dealt with before
/// the search can go on), or when all its candidates are tested. An outcome this version does not know
/// (`Verdict` is `#[non_exhaustive]`) counts as a hit too, since it is not a proof of compositeness.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FirstHit;

impl RetireRule for FirstHit {
    type Outcome = Verdict;

    fn is_hit(&self, outcome: &Verdict) -> bool {
        *outcome != Verdict::Composite
    }
}

/// The `primality/v1` [`Codebook`](crate::io::Codebook): the codes of [`Verdict::byte`] (0 composite,
/// 1 probable prime, 2 retest), which are also the bytes the `bigmont` driver has always written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrimalityV1;

impl crate::io::Codebook for PrimalityV1 {
    const ID: &'static str = "primality/v1";
    type Outcome = Verdict;

    fn code(outcome: Verdict) -> u8 {
        outcome.byte()
    }

    fn outcome(code: u8) -> Option<Verdict> {
        match code {
            0 => Some(Verdict::Composite),
            1 => Some(Verdict::ProbablePrime),
            2 => Some(Verdict::Retest),
            _ => None,
        }
    }
}
