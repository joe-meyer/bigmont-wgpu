//! Events the library reports to its caller instead of printing them.
//!
//! The tuner and the self-test never write to stderr (in a browser nobody would see it). Functions
//! that have something worth logging take an [`Observer`] and hand it [`Event`]s; the caller decides whether
//! to print, count or ignore them. [`Silent`] ignores everything.

use crate::kernel::KernelConfig;

/// Something the library did that a caller may want to log. More variants will be added (device
/// loss, re-checks, alarms), so a `match` outside this crate needs a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Event<'a> {
    /// The tuner timed a candidate configuration.
    Timed {
        /// The configuration that was timed.
        cfg: &'a KernelConfig,
        /// Its measured rate: Montgomery squarings per second of one number each.
        squarings_per_sec: f64,
    },
    /// The tuner dropped a candidate because its timing run or its self-test failed on a healthy
    /// device. `reason` names the configuration.
    Skipped {
        /// Why it was dropped; names the configuration.
        reason: &'a str,
    },
    /// A cached tuning winner failed its self-test, so its size class is tuned again.
    CachedFailed {
        /// The cached configuration.
        cfg: &'a KernelConfig,
        /// The self-test failure.
        reason: &'a str,
    },
}

/// Receives the library's [`Event`]s. The default method ignores them.
pub trait Observer {
    /// Called once per event, in the order the events happen.
    fn event(&self, event: &Event<'_>) {
        let _ = event;
    }
}

/// An [`Observer`] that ignores every event.
#[derive(Clone, Copy, Debug, Default)]
pub struct Silent;

impl Observer for Silent {}
