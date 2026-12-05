//! The primality problem: "is n a (probable) prime?", and its answer type.
//!
//! A method implements [`PrimalityTest`]. Today's is the base-2 [`Fermat`] test, on the CPU
//! ([`crate::executor::cpu`]) or the GPU ([`crate::executor::gpu::runner::Runner`]); later ones
//! (Miller-Rabin, BPSW) answer with the same [`Verdict`] (defined one layer down, in a module of its own, so the
//! executors can answer with it too). [`crate::policy::AnyPrimalityTest`] is the closed set of them for code
//! that does not care which. Proving methods (Proth, ECPP) will have their own
//! outcome, since they answer a different question.

mod fermat;

pub use crate::verdict::Verdict;
pub use fermat::Fermat;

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

/// The primality problem's [`RetireRule`](crate::schedule::RetireRule) (implemented in
/// [`crate::schedule`], so this module does not depend on the one above it): a group of candidates (the numbers of one `k`) is finished
/// at its first [`Verdict::ProbablePrime`] or [`Verdict::Retest`] (a retest has to be dealt with before
/// the search can go on), or when all its candidates are tested. An outcome this version does not know
/// (`Verdict` is `#[non_exhaustive]`) counts as a hit too, since it is not a proof of compositeness.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FirstHit;

/// The `primality/v1` [`Codebook`](crate::io::Codebook): the codes of [`Verdict::byte`] (0 composite,
/// 1 probable prime, 2 retest), which are also the bytes the command-line driver has always written.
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
