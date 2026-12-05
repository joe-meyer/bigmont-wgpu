//! Early exit and the Gerbicz check on the real binary.

use crate::early_exit::*;
use crate::support::*;
use megamath::schedule::fixed_boundaries as schedule;
use megamath_cli::formats;

#[test]
fn ee_runs_end_to_end_on_the_gpu() {
    if !gpu_available() {
        return;
    }
    // 50 ks of 12, all 190-bit (the engine batches by exact bit length and sends 64 or more to the GPU):
    // the first wave (6 per k) is 300 candidates.
    let primes: Vec<Vec<u32>> = (0..50u32)
        .map(|k| if k % 3 == 0 { vec![] } else { vec![k % 11] })
        .collect();
    let spec: Vec<(u32, &[u32])> = primes.iter().map(|p| (12u32, p.as_slice())).collect();
    let d = build_with(&spec, 4242, |_| 190);
    let dir = ee_dir("ee-gpu", &d);
    let cache = dir.join("tune.cache");
    let sizes = s(&dir.join("sizes.bin")).to_string();
    let (cand, out_path) = (dir.join("cand.bin"), dir.join("o.bin"));
    let args = [
        s(&cand),
        s(&out_path),
        "--backend",
        "gpu",
        "--cache",
        s(&cache),
        "--ee",
        sizes.as_str(),
    ];
    let out = run(megamath(&args));
    ok(&out);
    let (want, tested, waves) = model(&d.plain, &d.sizes, &schedule(6, 1.15, 12), 3);
    assert_eq!(verdicts_of(&dir.join("o.bin")), want);
    let sum = summary(&out);
    assert_eq!(field(&sum, "tested"), tested.to_string());
    assert_eq!(field(&sum, "waves"), waves.to_string());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("GPU:") && !err.contains("(gpu 0,"),
        "the waves ran on the GPU: {err}"
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_gec_run_writes_the_same_verdicts_as_a_plain_run() {
    if !gpu_available() {
        return;
    }
    let dir = tmp_dir("gec-clean");
    let cand = candidates(&dir);
    let cache = dir.join("tune.cache");
    let mut files = Vec::new();
    for (name, extra) in [("plain.bin", None), ("gec.bin", Some("--gec"))] {
        let verdict = dir.join(name);
        let mut args = vec![
            cand.to_str().unwrap(),
            verdict.to_str().unwrap(),
            "--backend",
            "gpu",
            "--cache",
            cache.to_str().unwrap(),
        ];
        args.extend(extra);
        let out = run(megamath(&args));
        assert_eq!(
            code(&out),
            Some(0),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        if extra.is_some() {
            assert!(
                String::from_utf8_lossy(&out.stderr).contains("GEC alarms 0"),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        files.push(formats::read_verdicts(&verdict).unwrap().codes);
    }
    assert_eq!(files[0], files[1]);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_cpu_gec_run_writes_the_same_verdicts_as_a_plain_run_and_reports_no_alarms() {
    // No GPU needed: `--backend cpu` checks every candidate on the CPU.
    let dir = tmp_dir("gec-cpu");
    let cand = candidates(&dir);
    let mut files = Vec::new();
    for (name, extra) in [("plain.bin", None), ("gec.bin", Some("--gec"))] {
        let verdict = dir.join(name);
        let mut args = vec![
            cand.to_str().unwrap(),
            verdict.to_str().unwrap(),
            "--backend",
            "cpu",
            "--no-cache",
        ];
        args.extend(extra);
        let out = run(megamath(&args));
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(code(&out), Some(0), "{err}");
        assert!(err.contains("GEC alarms 0"), "{err}");
        assert!(err.contains("(gpu 0, cpu 80)"), "{err}");
        files.push(formats::read_verdicts(&verdict).unwrap().codes);
    }
    assert_eq!(files[0], files[1]);
    assert_eq!(files[0].len(), 80);
    let _ = std::fs::remove_dir_all(dir);
}
