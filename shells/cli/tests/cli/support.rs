//! What the command-line tests share: running the binary and making files for it.

use crate::common;
use megamath_cli::formats;
use megamath_support::{XorShift64, random_odd_modulus};
use num_bigint::BigUint;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

pub(crate) fn megamath(args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_megamath"));
    c.args(args);
    c
}

pub(crate) fn run(mut c: Command) -> Output {
    c.output().expect("run megamath")
}

pub(crate) fn code(out: &Output) -> Option<i32> {
    out.status.code()
}

pub(crate) fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("megamath-cli-test-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The engine's GPU backend needs an adapter with subgroups; see `common::usable_gpu`.
pub(crate) fn gpu_available() -> bool {
    common::usable_gpu()
}

/// 80 odd 1019-bit candidates (above the engine's 64-candidate GPU threshold), written to `dir`.
pub(crate) fn candidates(dir: &Path) -> PathBuf {
    let mut rng = XorShift64::new(5);
    let ns: Vec<BigUint> = (0..80)
        .map(|_| random_odd_modulus(&mut rng, 1019))
        .collect();
    let p = dir.join("cand.bin");
    formats::write_candidates(&p, &ns).unwrap();
    p
}

pub(crate) fn files_in(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

pub(crate) fn has_int64() -> Option<bool> {
    megamath_cli::env::open_gpu().ok().map(|g| g.has_int64)
}

/// Whether a forced-32 test can run here; skips loudly (an error unless MEGAMATH_ALLOW_SKIP=1) when not.
pub(crate) fn int64_available() -> bool {
    match has_int64() {
        Some(true) => true,
        other => {
            common::record_skip(&format!("no int64 adapter (found: {other:?})"));
            false
        }
    }
}
