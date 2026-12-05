//! The tuning cache: default location, `MEGAMATH_CACHE`, `--no-cache`, and the `tune` subcommand.

use crate::support::*;

#[test]
fn megamath_cache_env_names_the_default_cache_and_no_cache_disables_it() {
    if !gpu_available() {
        return;
    }
    let dir = tmp_dir("cache");
    let cand = candidates(&dir);
    let cache_dir = dir.join("nested").join("cache-dir"); // parent does not exist yet
    let cache = cache_dir.join("tune.cache");

    let mut c = megamath(&[
        cand.to_str().unwrap(),
        dir.join("v1.bin").to_str().unwrap(),
        "--backend",
        "gpu",
        "--no-cache",
    ]);
    c.env("MEGAMATH_CACHE", &cache);
    let out = run(c);
    assert_eq!(
        code(&out),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !cache.exists() && !cache_dir.exists(),
        "--no-cache must not create the cache"
    );

    let mut c = megamath(&[
        cand.to_str().unwrap(),
        dir.join("v2.bin").to_str().unwrap(),
        "--backend",
        "gpu",
    ]);
    c.env("MEGAMATH_CACHE", &cache);
    let out = run(c);
    assert_eq!(
        code(&out),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        cache.exists(),
        "the default (here MEGAMATH_CACHE) cache is written"
    );
    assert_eq!(
        files_in(&cache_dir),
        ["tune.cache"],
        "an atomic write leaves no temporary file"
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_tune_subcommand_writes_the_cache() {
    if !gpu_available() {
        return;
    }
    let dir = tmp_dir("tune");
    let cache = dir.join("tune.cache");
    let out = run(megamath(&[
        "tune",
        "--bits",
        "1019",
        "--cache",
        cache.to_str().unwrap(),
    ]));
    assert_eq!(
        code(&out),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::fs::read_to_string(&cache).expect("tune writes the cache");
    // Auto may pick either scheme: the line must parse as a winner of one of them (the value is the
    // last two `|` fields, `<unrolled|unrolled32> <tpi> <wg>|<rate>`), under the Auto key
    // (`name|backend|driver|any|generation|class`).
    let line = text
        .lines()
        .find(|l| !l.is_empty())
        .expect("one cache line");
    let mut fields = line.rsplitn(3, '|');
    let (rate, shape, key) = (
        fields.next().unwrap(),
        fields.next().unwrap(),
        fields.next().unwrap(),
    );
    assert!(
        megamath::tune::parse_value_shape(&format!("{shape}|{rate}")).is_some(),
        "{text}"
    );
    assert!(
        key.contains("|any|") && !key.contains("only-"),
        "tune with the default --limbs uses the Auto (`any`) key: {text}"
    );
    assert_eq!(files_in(&dir), ["tune.cache"]);
    let _ = std::fs::remove_dir_all(dir);
}
