//! `--lock`.

use crate::early_exit::*;
use crate::support::*;
use megamath::schedule::fixed_boundaries as schedule;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Output, Stdio};
use std::time::Duration;

/// Runs megamath with `args` while this test holds an exclusive lock on `lock`, releasing it `hold` after
/// the child reports that it is waiting for it. Returns the child's output.
pub(crate) fn run_while_locked(args: &[&str], lock: &Path, hold: Duration) -> Output {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock)
        .unwrap();
    file.lock().unwrap();
    let mut child = megamath(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn megamath");
    let mut stderr = BufReader::new(child.stderr.take().unwrap());
    let mut seen = String::new();
    loop {
        let mut line = String::new();
        let n = stderr
            .read_line(&mut line)
            .expect("read the child's stderr");
        assert!(
            n > 0,
            "the child exited without waiting for the lock: {seen}"
        );
        seen.push_str(&line);
        if line.contains("waiting for the lock") {
            break;
        }
    }
    std::thread::sleep(hold);
    file.unlock().unwrap();
    let mut rest = String::new();
    stderr.read_to_string(&mut rest).unwrap();
    let mut stdout = String::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut stdout)
        .unwrap();
    let status = child.wait().unwrap();
    Output {
        status,
        stdout: stdout.into_bytes(),
        stderr: (seen + &rest).into_bytes(),
    }
}

#[test]
pub(crate) fn lock_waits_for_the_holder_and_the_ee_summary_reports_the_wait() {
    let d = mixed();
    let dir = ee_dir("ee-lock", &d);
    let lock = dir.join("gpu.lock");
    assert!(!lock.exists());
    let (cand, sizes, out) = (
        s(&dir.join("cand.bin")).to_string(),
        s(&dir.join("sizes.bin")).to_string(),
        s(&dir.join("o.bin")).to_string(),
    );
    let args = [
        cand.as_str(),
        out.as_str(),
        "--backend",
        "cpu",
        "--no-cache",
        "--ee",
        sizes.as_str(),
        "--lock",
        s(&lock),
    ];
    let hold = Duration::from_millis(500);
    let o = run_while_locked(&args, &lock, hold);
    ok(&o);
    let err = String::from_utf8_lossy(&o.stderr);
    let after = err
        .split("lock wait ")
        .nth(1)
        .expect("lock wait in the summary");
    let waited: f64 = after.split('s').next().unwrap().parse().unwrap();
    assert!(
        waited >= hold.as_secs_f64() - 0.01,
        "reported a lock wait of {waited}s for a {hold:?} hold: {err}"
    ); // %.2f rounds
    let (want, _, _) = model(&d.plain, &d.sizes, &schedule(6, 1.15, s_max(&d.sizes)), 3);
    assert_eq!(verdicts_of(&dir.join("o.bin")), want);
    assert!(lock.exists());
    let again = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock)
        .unwrap();
    again
        .try_lock()
        .expect("the child released the lock when it exited");
    again.unlock().unwrap();

    // Uncontended: no waiting message and a near-zero wait.
    let o = ee_run(&dir, "o2.bin", &["--ee", &sizes, "--lock", s(&lock)]);
    ok(&o);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!err.contains("waiting for the lock"), "{err}");
    assert!(err.contains("(lock wait 0.0"), "{err}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
pub(crate) fn lock_works_in_plain_mode_too_and_is_no_longer_ignored() {
    let d = mixed();
    let dir = ee_dir("plain-lock", &d);
    let lock = dir.join("plain.lock");
    let (cand, out) = (
        s(&dir.join("cand.bin")).to_string(),
        s(&dir.join("o.bin")).to_string(),
    );
    let args = [
        cand.as_str(),
        out.as_str(),
        "--backend",
        "cpu",
        "--no-cache",
        "--lock",
        s(&lock),
    ];

    // `run_while_locked` itself proves the child waited: it fails unless the child reports waiting.
    let o = run_while_locked(&args, &lock, Duration::from_millis(500));
    ok(&o);
    assert_eq!(verdicts_of(&dir.join("o.bin")), d.plain);
    assert!(
        !String::from_utf8_lossy(&o.stderr).contains("accepted and ignored"),
        "--lock is real now"
    );

    let fresh = dir.join("fresh.lock");
    let o = ee_run(&dir, "o2.bin", &["--lock", s(&fresh)]);
    ok(&o);
    assert!(fresh.exists(), "the lock file is created");
    assert!(!String::from_utf8_lossy(&o.stderr).contains("accepted and ignored"));
    assert_eq!(verdicts_of(&dir.join("o2.bin")), d.plain);
    // --repeat is still accepted and ignored.
    let o = ee_run(&dir, "o3.bin", &["--repeat", "2"]);
    ok(&o);
    assert!(String::from_utf8_lossy(&o.stderr).contains("--repeat is accepted and ignored"));
    let _ = std::fs::remove_dir_all(dir);
}
