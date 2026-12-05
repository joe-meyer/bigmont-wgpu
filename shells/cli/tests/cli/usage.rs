//! Usage errors and `--help`.

use crate::support::{code, megamath, run};

#[test]
fn no_arguments_is_a_usage_error_with_exit_code_2() {
    let out = run(megamath(&[]));
    assert_eq!(code(&out), Some(2));
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("usage:"),
        "usage goes to stderr"
    );
}

#[test]
fn help_exits_0_and_prints_usage() {
    for flag in ["--help", "-h"] {
        let out = run(megamath(&[flag]));
        assert_eq!(code(&out), Some(0), "{flag}");
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("usage:"),
            "{flag}"
        );
    }
}

#[test]
fn unknown_flags_and_missing_positionals_exit_2() {
    assert_eq!(code(&run(megamath(&["--bogus"]))), Some(2));
    assert_eq!(code(&run(megamath(&["only-one-file"]))), Some(2));
    assert_eq!(code(&run(megamath(&["canary", "only-one-file"]))), Some(2));
}

#[test]
fn cache_and_no_cache_together_are_a_usage_error() {
    assert_eq!(
        code(&run(megamath(&["a", "b", "--cache", "x", "--no-cache"]))),
        Some(2)
    );
}
