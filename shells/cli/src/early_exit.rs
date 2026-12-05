//! In-driver early exit: candidates are grouped into "k"s by a sizes file and tested in waves; a k
//! that has produced a probable prime is retired and its remaining candidates are never tested.

use crate::engine::Engine;
use megamath::Error;
use megamath::schedule::{RetireRule, Search, WavePlan, fixed_boundaries};
use num_bigint::BigUint;

/// Wave boundaries `[0, b1, b2, ..., s_max]`: wave `w` covers positions `[b[w-1], b[w])` of every
/// k still alive (see `megamath::schedule::fixed_boundaries`, which this calls).
pub fn schedule(chunk: i32, growth: f64, s_max: u32) -> Vec<u32> {
    fixed_boundaries(chunk, growth, s_max)
}

/// Anything that can classify candidates: 0 for composite, 1 for probable prime, in input order.
pub trait VerdictSource {
    fn verdicts(&mut self, ns: &[BigUint]) -> Result<Vec<u8>, String>;
}

impl VerdictSource for Engine {
    fn verdicts(&mut self, ns: &[BigUint]) -> Result<Vec<u8>, String> {
        Engine::verdicts(self, ns)
    }
}

/// What a wave run produced.
#[derive(Debug, PartialEq, Eq)]
pub struct EeOutcome {
    /// One byte per candidate: the source's verdict if tested, `marker` if skipped.
    pub verdicts: Vec<u8>,
    /// Candidates sent to the source.
    pub tested: u64,
    /// Source calls that carried at least one candidate.
    pub waves: u32,
    /// Tested candidates the source called probable primes (verdict 1). Skipped positions are never
    /// counted, whatever the marker is.
    pub prp: u64,
    /// Tested candidates the source flagged with verdict 2 (a Gerbicz alarm).
    pub alarms: u64,
}

/// The driver's retire rule: a k ends at a verdict byte 1 (probable prime) or 2 (a Gerbicz alarm).
/// The outcome is the raw byte, so a source's bytes are kept as it gave them.
struct ByteHit;

impl RetireRule for ByteHit {
    type Outcome = u8;

    fn is_hit(&self, outcome: &u8) -> bool {
        *outcome == 1 || *outcome == 2
    }
}

/// Tests `numbers` in waves. `sizes[k]` consecutive candidates belong to k number `k`; wave `w`
/// (1-based) tests positions `[tested, min(size, boundaries[w]))` of every k still alive and then
/// retires each k that produced a hit (verdict 1, or 2 for a Gerbicz alarm) or has been tested to
/// its end. Skipped positions keep `marker` in the result. Stops at the first wave with nothing to
/// test. `sizes` must sum to `numbers.len()`. This is `megamath::schedule::Search` with explicit
/// boundaries, blocking on each wave.
pub fn run_waves(
    src: &mut impl VerdictSource,
    numbers: &[BigUint],
    sizes: &[u32],
    boundaries: &[u32],
    marker: u8,
) -> Result<EeOutcome, String> {
    let mut search = Search::new(
        numbers,
        sizes,
        WavePlan::Boundaries(boundaries.to_vec()),
        ByteHit,
    )
    .map_err(|e| e.to_string())?;
    pollster::block_on(async {
        while search
            .step_with(async |batch: &[BigUint]| src.verdicts(batch).map_err(Error::Failed))
            .await?
            .is_some()
        {}
        Ok::<(), Error>(())
    })
    .map_err(|e| e.to_string())?;
    let done = search.finish();
    let (mut prp, mut alarms) = (0u64, 0u64);
    for v in done.outcomes.iter().flatten() {
        prp += u64::from(*v == 1);
        alarms += u64::from(*v == 2);
    }
    Ok(EeOutcome {
        verdicts: done.outcomes.iter().map(|v| v.unwrap_or(marker)).collect(),
        tested: done.tested,
        waves: done.waves,
        prp,
        alarms,
    })
}
