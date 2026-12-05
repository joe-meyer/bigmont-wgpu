//! Scheduling: which candidates to test next, and when a group of them is done.
//!
//! A search tests numbers that come in *groups* (a sieve's survivors for one `k`, say) in *waves*. A
//! wave takes the next few positions of every group still alive and runs them as one batch, because a
//! batch drawn from many groups is the unit of work a GPU needs (a per-number iterator would starve
//! it). After each wave a [`RetireRule`] decides which groups are finished; the numbers behind a
//! retired group are never tested.
//!
//! [`Search`] is a pull-based driver: the caller steps it and may report progress, cancel or yield
//! between waves. It knows nothing about the problem: the *method* that answers a wave is passed to
//! each step, and the *rule* comes with the problem (for primality, [`crate::primality::FirstHit`]).
//!
//! ```
//! # use megamath::schedule::{Search, WavePlan};
//! # use megamath::primality::{FirstHit, Fermat};
//! # pollster::block_on(async {
//! let numbers: Vec<_> = [9u32, 15, 7, 21, 25, 11].map(num_bigint::BigUint::from).to_vec();
//! // Two groups of three; the first holds a prime at its third position.
//! let mut search = Search::new(&numbers, &[3, 3], WavePlan::default(), FirstHit)?;
//! let mut test = Fermat::cpu(1);
//! while let Some(wave) = search.step(&mut test).await? {
//!     assert!(wave.tested > 0);
//! }
//! let outcome = search.finish();
//! assert!(outcome.outcomes[2].is_some_and(|v| v.passes()));
//! # Ok::<(), megamath::Error>(())
//! # }).unwrap();
//! ```

use crate::error::Error;
use crate::primality::{FirstHit, PrimalityTest, Verdict};
use num_bigint::BigUint;

/// Wave boundaries `[0, b1, b2, ..., s_max]`: wave `w` covers positions `[b[w-1], b[w])` of every
/// group still alive. The first step is `chunk`; the step is multiplied by `growth` after each wave
/// when `growth > 1.0`, rounded half to even, clamped to at least 1, and the last boundary is
/// capped at `s_max` (the largest group size). `chunk <= 0` therefore gives steps of 1 whatever the
/// growth (`0 * growth` is still 0), and `s_max == 0` gives `[0]` (nothing to test).
pub fn fixed_boundaries(chunk: i32, growth: f64, s_max: u32) -> Vec<u32> {
    let s = i64::from(s_max);
    let mut bounds = vec![0u32];
    let mut at = 0i64;
    let mut c = f64::from(chunk);
    while at < s {
        // `as i64` saturates (and maps NaN to 0), so a runaway `c` cannot overflow.
        let step = (c.round_ties_even() as i64).max(1);
        at = at.saturating_add(step).min(s);
        bounds.push(u32::try_from(at).expect("at <= s_max"));
        if growth > 1.0 {
            c *= growth;
        }
    }
    bounds
}

/// Whether [`fixed_boundaries`] with these arguments would return more than `limit` boundaries.
/// Walks the same steps but only counts, and stops at the limit, so it never allocates: a driver can
/// refuse an absurd `chunk`/`growth` before it builds the schedule.
pub fn boundaries_exceed(chunk: i32, growth: f64, s_max: u32, limit: u64) -> bool {
    let s = i64::from(s_max);
    let (mut at, mut c, mut n) = (0i64, f64::from(chunk), 1u64); // the schedule starts with boundary 0
    if n > limit {
        return true;
    }
    while at < s {
        n += 1;
        if n > limit {
            return true;
        }
        at = at
            .saturating_add((c.round_ties_even() as i64).max(1))
            .min(s);
        if growth > 1.0 {
            c *= growth;
        }
    }
    false
}

/// Which positions to test next, across all live groups.
#[derive(Clone, Debug, PartialEq)]
pub enum WavePlan {
    /// Boundaries that do not depend on the answers: the first wave takes `chunk` positions of every
    /// live group, and each later wave takes `growth` times more (see [`fixed_boundaries`]). This is
    /// what the command-line driver's `--chunk` and `--growth` mean, and the default.
    Fixed {
        /// Positions per group in the first wave (at most 0 means one at a time).
        chunk: i32,
        /// The factor of each later wave; `1.0` (or less) keeps the step constant.
        growth: f64,
    },
    /// Waves that aim at `target_batch` numbers each: the next wave ends at the smallest position at
    /// which the live groups together have at least that many untested numbers (or at the end of the
    /// longest group, when they have fewer). As groups retire, the positions per group grow, so every dispatch stays about as
    /// large as the device wants.
    Adaptive {
        /// The wave size to aim at; at least 1.
        target_batch: usize,
    },
    /// Boundaries the caller made: `[0, b1, b2, ...]` as in [`fixed_boundaries`]. A boundary at or
    /// below what every live group has already tested makes an empty wave, which ends the search.
    Boundaries(Vec<u32>),
}

impl Default for WavePlan {
    /// The driver's defaults: 6 positions first, each later wave 1.15 times more.
    fn default() -> WavePlan {
        WavePlan::Fixed {
            chunk: 6,
            growth: 1.15,
        }
    }
}

/// When a group is finished, from the problem's point of view.
pub trait RetireRule {
    /// What the method answers for one number.
    type Outcome: Copy;

    /// Whether `outcome` ends its group: the group is retired after the wave that produced it, and
    /// its later positions are skipped. (A group is also retired when all its positions are tested.)
    fn is_hit(&self, outcome: &Self::Outcome) -> bool;
}

/// What one [`Search::step`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wave {
    /// Numbers tested in this wave.
    pub tested: usize,
    /// Groups retired by this wave (a hit, or tested to their end).
    pub retired: usize,
    /// Groups still alive after it.
    pub live: usize,
}

/// What a finished search produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchOutcome<O> {
    /// One entry per number, in the order given: the method's answer, or `None` for a number that was
    /// never tested because its group retired first (a skipped position).
    pub outcomes: Vec<Option<O>>,
    /// Numbers sent to the method.
    pub tested: u64,
    /// Method calls that carried at least one number.
    pub waves: u32,
}

impl SearchOutcome<Verdict> {
    /// Tested numbers answered [`Verdict::ProbablePrime`]. A skipped position (`None`) never counts.
    pub fn probable_primes(&self) -> u64 {
        self.count(Verdict::ProbablePrime)
    }

    /// Tested numbers answered [`Verdict::Retest`] (a Gerbicz alarm).
    pub fn retests(&self) -> u64 {
        self.count(Verdict::Retest)
    }

    fn count(&self, verdict: Verdict) -> u64 {
        self.outcomes
            .iter()
            .filter(|o| **o == Some(verdict))
            .count() as u64
    }
}

/// One group's progress.
struct Group {
    /// Index of the group's first number.
    off: usize,
    size: u32,
    /// Positions `[0, tested)` have been tested.
    tested: u32,
}

impl Group {
    /// End (exclusive) of this group's positions in a wave that stops at `bound`. Never before
    /// `tested`, so boundaries that fail to increase cannot move a group backwards.
    fn wave_end(&self, bound: u32) -> u32 {
        self.size.min(bound).max(self.tested)
    }
}

enum PlanState {
    Bounds { bounds: Vec<u32>, next: usize },
    Adaptive { target: u64 },
}

/// A search over groups of numbers. See the module docs.
pub struct Search<'a, R: RetireRule> {
    numbers: &'a [BigUint],
    groups: Vec<Group>,
    /// Indices of the groups still alive, in group order; shrinks after each wave.
    alive: Vec<usize>,
    outcomes: Vec<Option<R::Outcome>>,
    plan: PlanState,
    /// The largest group size.
    longest: u32,
    rule: R,
    tested: u64,
    waves: u32,
    done: bool,
    // Scratch, reused by every wave.
    idx: Vec<usize>,
    batch: Vec<BigUint>,
}

impl<'a, R: RetireRule> Search<'a, R> {
    /// A search over `numbers`, where `sizes[g]` consecutive numbers belong to group `g`. `Err`
    /// ([`Error::Invalid`]) when the sizes do not sum to the number of numbers.
    pub fn new(
        numbers: &'a [BigUint],
        sizes: &[u32],
        plan: WavePlan,
        rule: R,
    ) -> Result<Search<'a, R>, Error> {
        let sum: u64 = sizes.iter().map(|&s| u64::from(s)).sum();
        if sum != numbers.len() as u64 {
            return Err(Error::Invalid(format!(
                "sizes sum {sum} != count {}",
                numbers.len()
            )));
        }
        let mut groups = Vec::with_capacity(sizes.len());
        let mut off = 0usize;
        for &size in sizes {
            groups.push(Group {
                off,
                size,
                tested: 0,
            });
            off += size as usize;
        }
        let longest = sizes.iter().copied().max().unwrap_or(0);
        let plan = match plan {
            WavePlan::Fixed { chunk, growth } => PlanState::Bounds {
                bounds: fixed_boundaries(chunk, growth, longest),
                next: 1,
            },
            WavePlan::Boundaries(bounds) => PlanState::Bounds { bounds, next: 1 },
            WavePlan::Adaptive { target_batch } => PlanState::Adaptive {
                target: target_batch.max(1) as u64,
            },
        };
        Ok(Search {
            numbers,
            alive: (0..groups.len()).collect(),
            groups,
            outcomes: vec![None; numbers.len()],
            plan,
            longest,
            rule,
            tested: 0,
            waves: 0,
            done: false,
            idx: Vec::new(),
            batch: Vec::new(),
        })
    }

    /// The position the next wave stops at, or `None` when the plan has no more waves.
    fn next_bound(&self) -> Option<u32> {
        match &self.plan {
            PlanState::Bounds { bounds, next } => bounds.get(*next).copied(),
            PlanState::Adaptive { target } => Some(self.adaptive_bound(*target)),
        }
    }

    /// The smallest position at which the live groups hold `target` untested numbers together, or the
    /// longest group's size when they never do.
    fn adaptive_bound(&self, target: u64) -> u32 {
        let total = |bound: u32| -> u64 {
            self.alive
                .iter()
                .map(|&g| {
                    let g = &self.groups[g];
                    u64::from(g.wave_end(bound) - g.tested)
                })
                .sum()
        };
        let (mut lo, mut hi) = (1u32, self.longest.max(1));
        if total(hi) < target {
            return hi;
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if total(mid) >= target {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    /// Runs the next wave with `run`, which answers one outcome per number it is given, in order, and
    /// retires the groups the rule finishes. `Ok(None)` when the search is over: the plan has no more
    /// waves, or the next wave would be empty. An error from `run` (or a reply of the wrong length)
    /// leaves the search as it was before the wave, so the wave can be tried again.
    pub async fn step_with(
        &mut self,
        mut run: impl AsyncFnMut(&[BigUint]) -> Result<Vec<R::Outcome>, Error>,
    ) -> Result<Option<Wave>, Error> {
        if self.done {
            return Ok(None);
        }
        let Some(bound) = self.next_bound() else {
            self.done = true;
            return Ok(None);
        };
        self.idx.clear();
        for &g in &self.alive {
            let g = &self.groups[g];
            self.idx
                .extend((g.tested..g.wave_end(bound)).map(|p| g.off + p as usize));
        }
        if self.idx.is_empty() {
            self.done = true;
            return Ok(None);
        }
        self.batch.clear();
        self.batch
            .extend(self.idx.iter().map(|&i| self.numbers[i].clone()));
        let reply = run(&self.batch).await?;
        if reply.len() != self.idx.len() {
            return Err(Error::Failed(format!(
                "verdict source returned {} verdicts for {} candidates",
                reply.len(),
                self.idx.len()
            )));
        }
        for (&i, &outcome) in self.idx.iter().zip(&reply) {
            self.outcomes[i] = Some(outcome);
        }
        if let PlanState::Bounds { next, .. } = &mut self.plan {
            *next += 1;
        }
        self.waves += 1;
        self.tested += self.idx.len() as u64;
        let before = self.alive.len();
        let (groups, outcomes, rule) = (&mut self.groups, &self.outcomes, &self.rule);
        self.alive.retain(|&g| {
            let g = &mut groups[g];
            let hi = g.wave_end(bound);
            let hit = outcomes[g.off + g.tested as usize..g.off + hi as usize]
                .iter()
                .flatten()
                .any(|o| rule.is_hit(o));
            g.tested = hi;
            !(hit || g.tested >= g.size)
        });
        Ok(Some(Wave {
            tested: self.idx.len(),
            retired: before - self.alive.len(),
            live: self.alive.len(),
        }))
    }

    /// Steps with `run` until the search is over (see [`Search::step_with`]). On `Err` the search is
    /// as it was before the failed wave; [`Search::finish`] still gives what was answered so far.
    pub async fn run_with(
        &mut self,
        mut run: impl AsyncFnMut(&[BigUint]) -> Result<Vec<R::Outcome>, Error>,
    ) -> Result<(), Error> {
        while self.step_with(&mut run).await?.is_some() {}
        Ok(())
    }

    /// What was tested and answered so far (a finished search, or one given up on).
    pub fn finish(self) -> SearchOutcome<R::Outcome> {
        SearchOutcome {
            outcomes: self.outcomes,
            tested: self.tested,
            waves: self.waves,
        }
    }
}

impl RetireRule for FirstHit {
    type Outcome = Verdict;

    fn is_hit(&self, outcome: &Verdict) -> bool {
        *outcome != Verdict::Composite
    }
}

impl<R: RetireRule<Outcome = Verdict>> Search<'_, R> {
    /// [`Search::step_with`] with a primality test as the method.
    pub async fn step(&mut self, test: &mut impl PrimalityTest) -> Result<Option<Wave>, Error> {
        self.step_with(async |ns: &[BigUint]| test.verdicts(ns).await)
            .await
    }

    /// [`Search::run_with`] with a primality test as the method.
    pub async fn run(&mut self, test: &mut impl PrimalityTest) -> Result<(), Error> {
        self.run_with(async |ns: &[BigUint]| test.verdicts(ns).await)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Retires a group at a `1`.
    struct Ones;

    impl RetireRule for Ones {
        type Outcome = u8;
        fn is_hit(&self, outcome: &u8) -> bool {
            *outcome == 1
        }
    }

    fn numbers(count: u32) -> Vec<BigUint> {
        (0..count).map(BigUint::from).collect()
    }

    /// Answers `1` for the numbers in `hits`, `0` otherwise, and records every batch it is given.
    fn answerer(
        hits: &'static [u32],
        calls: &std::cell::RefCell<Vec<Vec<u32>>>,
    ) -> impl AsyncFnMut(&[BigUint]) -> Result<Vec<u8>, Error> {
        async move |ns: &[BigUint]| {
            let ids: Vec<u32> = ns.iter().map(|n| u32::try_from(n).unwrap()).collect();
            let reply = ids.iter().map(|i| u8::from(hits.contains(i))).collect();
            calls.borrow_mut().push(ids);
            Ok(reply)
        }
    }

    fn drain(
        search: &mut Search<'_, Ones>,
        hits: &'static [u32],
        calls: &std::cell::RefCell<Vec<Vec<u32>>>,
    ) -> Vec<Wave> {
        let mut waves = Vec::new();
        pollster::block_on(async {
            while let Some(w) = search
                .step_with(answerer(hits, calls))
                .await
                .expect("a wave")
            {
                waves.push(w);
            }
        });
        waves
    }

    #[test]
    fn the_fixed_plan_makes_the_documented_boundaries() {
        assert_eq!(fixed_boundaries(6, 1.0, 20), vec![0, 6, 12, 18, 20]);
        assert_eq!(fixed_boundaries(2, 1.25, 7), vec![0, 2, 4, 7]);
        assert_eq!(fixed_boundaries(0, 1.15, 3), vec![0, 1, 2, 3]);
        assert_eq!(fixed_boundaries(6, 1.15, 0), vec![0]);
        assert_eq!(fixed_boundaries(i32::MAX, 1.15, 10), vec![0, 10]);
    }

    #[test]
    fn boundaries_exceed_agrees_with_the_length_of_the_schedule() {
        for (chunk, growth, s_max) in [
            (6, 1.15, 100),
            (6, 1.0, 20),
            (0, 1.15, 3),
            (-4, 1.0, 2),
            (2, 1.75, 12),
            (i32::MAX, 1.15, 10),
            (3, f64::NAN, 7),
            (6, 1.15, 0),
        ] {
            let len = fixed_boundaries(chunk, growth, s_max).len() as u64;
            for limit in [0, len - 1, len, len + 1] {
                assert_eq!(
                    boundaries_exceed(chunk, growth, s_max, limit),
                    len > limit,
                    "{chunk} {growth} {s_max} limit {limit}"
                );
            }
        }
    }

    #[test]
    fn a_hit_retires_its_group_and_the_rest_of_it_is_skipped() {
        let ns = numbers(6);
        let mut search =
            Search::new(&ns, &[3, 3], WavePlan::Boundaries(vec![0, 1, 2, 3]), Ones).unwrap();
        let calls = Default::default();
        let waves = drain(&mut search, &[1], &calls);
        assert_eq!(*calls.borrow(), vec![vec![0, 3], vec![1, 4], vec![5]]);
        assert_eq!(
            waves,
            vec![
                Wave {
                    tested: 2,
                    retired: 0,
                    live: 2
                },
                Wave {
                    tested: 2,
                    retired: 1,
                    live: 1
                },
                Wave {
                    tested: 1,
                    retired: 1,
                    live: 0
                },
            ]
        );
        let out = search.finish();
        assert_eq!(
            out.outcomes,
            vec![Some(0), Some(1), None, Some(0), Some(0), Some(0)]
        );
        assert_eq!((out.tested, out.waves), (5, 3));
    }

    #[test]
    fn the_adaptive_plan_fills_its_target_and_grows_as_groups_retire() {
        let ns = numbers(40);
        let mut search = Search::new(
            &ns,
            &[10, 10, 10, 10],
            WavePlan::Adaptive { target_batch: 8 },
            Ones,
        )
        .unwrap();
        let calls = Default::default();
        // No hits: four groups of ten, eight numbers per wave, so five waves of eight.
        let waves = drain(&mut search, &[], &calls);
        assert_eq!(waves.iter().map(|w| w.tested).collect::<Vec<_>>(), [8; 5]);
        assert_eq!(search.finish().tested, 40);

        // A hit in the first wave retires its group, so later waves take more positions of the rest.
        let mut search = Search::new(
            &ns,
            &[10, 10, 10, 10],
            WavePlan::Adaptive { target_batch: 8 },
            Ones,
        )
        .unwrap();
        let calls = Default::default();
        let waves = drain(&mut search, &[0], &calls);
        assert_eq!(waves[0].retired, 1);
        // Wave one took two positions of each group and group 0's first number hit, so group 0 is
        // out. The three left aim at 8 numbers: positions 2 to 4 (9 numbers), 5 to 7 (9), and the
        // last two positions (6, fewer than the target because that is all there is).
        assert_eq!(
            waves.iter().map(|w| w.tested).collect::<Vec<_>>(),
            [8, 9, 9, 6]
        );
        let out = search.finish();
        assert_eq!(
            out.outcomes[2..10],
            [None; 8],
            "group 0's later positions were skipped"
        );
        assert_eq!((out.tested, out.waves), (32, 4));
    }

    #[test]
    fn the_adaptive_plan_takes_what_is_left_when_the_target_is_larger() {
        let ns = numbers(5);
        let mut search =
            Search::new(&ns, &[3, 2], WavePlan::Adaptive { target_batch: 100 }, Ones).unwrap();
        let calls = Default::default();
        let waves = drain(&mut search, &[], &calls);
        assert_eq!(waves.len(), 1);
        assert_eq!(*calls.borrow(), vec![vec![0, 1, 2, 3, 4]]);
        // A target of 0 is treated as 1.
        let mut search =
            Search::new(&ns, &[5], WavePlan::Adaptive { target_batch: 0 }, Ones).unwrap();
        let calls = Default::default();
        let waves = drain(&mut search, &[], &calls);
        assert_eq!(waves.len(), 5);
    }

    #[test]
    fn sizes_that_do_not_sum_to_the_count_are_refused_before_anything_runs() {
        let ns = numbers(4);
        let err = Search::new(&ns, &[3, 4], WavePlan::default(), Ones)
            .err()
            .expect("a size mismatch");
        assert_eq!(err, Error::Invalid("sizes sum 7 != count 4".into()));
    }

    #[test]
    fn a_failed_wave_leaves_the_search_as_it_was_and_can_be_tried_again() {
        let ns = numbers(4);
        let mut search =
            Search::new(&ns, &[2, 2], WavePlan::Boundaries(vec![0, 1, 2]), Ones).unwrap();
        let err = pollster::block_on(
            search.step_with(async |_: &[BigUint]| Err(Error::Failed("device lost".into()))),
        )
        .expect_err("the method failed");
        assert_eq!(err.to_string(), "device lost");
        let short = pollster::block_on(search.step_with(async |_: &[BigUint]| Ok(vec![0u8])))
            .expect_err("one outcome for two numbers");
        assert!(short.to_string().contains('1') && short.to_string().contains('2'));
        // Nothing was recorded, so the same first wave runs now.
        let calls = Default::default();
        let waves = drain(&mut search, &[], &calls);
        assert_eq!(*calls.borrow(), vec![vec![0, 2], vec![1, 3]]);
        assert_eq!(waves.len(), 2);
    }

    #[test]
    fn nothing_to_test_ends_at_once_and_a_finished_search_stays_finished() {
        let mut search = Search::new(&[], &[], WavePlan::default(), Ones).unwrap();
        let calls = Default::default();
        assert!(drain(&mut search, &[], &calls).is_empty());
        assert!(calls.borrow().is_empty());
        let out = search.finish();
        assert_eq!((out.outcomes.len(), out.tested, out.waves), (0, 0, 0));
        let ns = numbers(2);
        let mut search = Search::new(&ns, &[0, 2], WavePlan::default(), Ones).unwrap();
        let calls = Default::default();
        assert_eq!(
            drain(&mut search, &[], &calls).len(),
            1,
            "empty groups cost nothing"
        );
        assert!(
            pollster::block_on(search.step_with(answerer(&[], &calls)))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_boundary_that_does_not_advance_ends_the_search_without_retesting() {
        let ns = numbers(6);
        let mut search =
            Search::new(&ns, &[3, 3], WavePlan::Boundaries(vec![0, 2, 1, 3]), Ones).unwrap();
        let calls = Default::default();
        drain(&mut search, &[], &calls);
        assert_eq!(*calls.borrow(), vec![vec![0, 1, 3, 4]]);
    }
}
