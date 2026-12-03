use megamath::kernel::{KernelConfig, Variant};
use megamath::observe::{Event, Observer, Silent};
use megamath::scheme::LimbScheme;
use std::sync::Mutex;

mod common;

/// Records every event as its `Debug` text.
#[derive(Default)]
struct Recorder(Mutex<Vec<String>>);

impl Observer for Recorder {
    fn event(&self, event: &Event<'_>) {
        self.0.lock().unwrap().push(format!("{event:?}"));
    }
}

#[test]
fn an_observer_receives_events_and_silent_ignores_them() {
    let cfg = KernelConfig::for_bits_scheme(LimbScheme::Limb13, 1019, 8, 64, Variant::Unrolled);
    let rec = Recorder::default();
    rec.event(&Event::Timed {
        cfg: &cfg,
        squarings_per_sec: 2.5,
    });
    rec.event(&Event::Skipped { reason: "why" });
    let got = rec.0.lock().unwrap().clone();
    assert_eq!(got.len(), 2);
    assert!(got[0].starts_with("Timed"), "{got:?}");
    assert!(got[1].contains("why"), "{got:?}");
    Silent.event(&Event::Skipped { reason: "ignored" }); // must compile and do nothing
}

#[test]
fn the_default_capacity_is_the_engines_batch_size() {
    assert_eq!(megamath::runner::DEFAULT_CAPACITY, 16384);
}
