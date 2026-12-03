//! Printing the library's events: the CLI's stderr lines, unchanged from when the tuner printed
//! them itself.

use megamath::observe::{Event, Observer};

/// Prints each [`Event`] as one stderr line.
#[derive(Clone, Copy, Debug, Default)]
pub struct StderrObserver;

impl Observer for StderrObserver {
    fn event(&self, event: &Event<'_>) {
        match event {
            Event::Timed {
                cfg,
                squarings_per_sec,
            } => eprintln!("tune {cfg:?}: {squarings_per_sec:.0} squarings/s"),
            Event::Skipped { reason } => eprintln!("skip {reason}"),
            Event::CachedFailed { cfg, reason } => {
                eprintln!("cached {cfg:?} failed its self-test ({reason}); retuning")
            }
            other => eprintln!("bigmont: {other:?}"),
        }
    }
}
