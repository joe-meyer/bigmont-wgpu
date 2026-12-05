//! `megamath canary`: the real binary's exit codes. (The pass/fail decision is the library's
//! `megamath::canary`, tested there.)

use megamath_cli::formats;
use megamath_support::{XorShift64, fermat_base2, random_odd_modulus};
use num_bigint::BigUint;
use std::path::PathBuf;
use std::process::{Command, Output};

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("megamath-canary-{}-{name}", std::process::id()))
}

struct Files(Vec<PathBuf>);
impl Drop for Files {
    fn drop(&mut self) {
        for p in &self.0 {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// A 20-candidate file of 128-bit numbers plus the matching verdict file.
fn fixture(tag: &str) -> (PathBuf, PathBuf, Vec<u8>, Files) {
    let mut rng = XorShift64::new(77);
    let ns: Vec<BigUint> = (0..20).map(|_| random_odd_modulus(&mut rng, 128)).collect();
    let want: Vec<u8> = ns.iter().map(|n| u8::from(fermat_base2(n))).collect();
    let (cand, expected) = (
        tmp(&format!("{tag}-cand.bin")),
        tmp(&format!("{tag}-expected.bin")),
    );
    formats::write_candidates(&cand, &ns).unwrap();
    formats::write_verdicts(&expected, formats::candidates_hash(&ns), &want).unwrap();
    let files = Files(vec![cand.clone(), expected.clone()]);
    (cand, expected, want, files)
}

fn canary(cand: &PathBuf, expected: &PathBuf) -> Output {
    Command::new(env!("CARGO_BIN_EXE_megamath"))
        .args(["canary"])
        .arg(cand)
        .arg(expected)
        .args(["--backend", "cpu", "--no-cache"])
        .output()
        .expect("run megamath")
}

#[test]
fn canary_exits_0_for_a_matching_verdict_file() {
    let (cand, expected, _, _files) = fixture("ok");
    let out = canary(&cand, &expected);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stderr).contains("canary ok"));
}

#[test]
fn canary_exits_1_when_one_verdict_byte_is_flipped() {
    let (cand, expected, want, _files) = fixture("flip");
    let mut flipped = want.clone();
    flipped[7] ^= 1;
    let hash = formats::read_candidates(&cand).unwrap().hash;
    formats::write_verdicts(&expected, hash, &flipped).unwrap();
    let out = canary(&cand, &expected);
    assert_eq!(
        out.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stderr).contains("canary FAILED"));
}

#[test]
fn canary_exits_1_on_a_length_mismatch() {
    let (cand, expected, want, _files) = fixture("len");
    let hash = formats::read_candidates(&cand).unwrap().hash;
    formats::write_verdicts(&expected, hash, &want[..want.len() - 1]).unwrap();
    let out = canary(&cand, &expected);
    assert_eq!(
        out.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stderr).contains("canary FAILED"));
}

#[test]
fn canary_refuses_expected_verdicts_that_answer_other_candidates() {
    let (cand, expected, want, _files) = fixture("hash");
    // The right verdicts, linked to some other batch: the results cannot belong to this input.
    formats::write_verdicts(&expected, [1; 32], &want).unwrap();
    let out = canary(&cand, &expected);
    assert_eq!(
        out.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stderr).contains("batch hash does not match"));
}
