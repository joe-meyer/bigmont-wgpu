#![allow(dead_code)]
pub mod faults;
// Shared with megamath-cli's tests, which include this same file.
mod gpu_env;
mod skip_log;
#[allow(unused_imports)]
pub use gpu_env::{
    open as gpu_from_env, poll_timeout as poll_timeout_from_env, selector as selector_from_env,
};
use megamath::executor::gpu::Gpu;
use megamath::kernel::KernelConfig;
use skip_log::log_skip;

/// Strict by default: a missing adapter or an unsupported configuration fails the test, so a skip
/// cannot masquerade as a pass. `MEGAMATH_ALLOW_SKIP=1` turns those cases into loud skips.
/// `MEGAMATH_REQUIRE_GPU=1` is accepted for compatibility (if both are set, strict wins).
pub fn skips_allowed() -> bool {
    let is_one = |name: &str| std::env::var(name).is_ok_and(|v| v == "1");
    is_one("MEGAMATH_ALLOW_SKIP") && !is_one("MEGAMATH_REQUIRE_GPU")
}

pub fn skip(msg: String) {
    if !skips_allowed() {
        panic!("{msg} (set MEGAMATH_ALLOW_SKIP=1 to allow skips)");
    }
    eprintln!("SKIP {msg}");
    log_skip(&msg);
}

/// The selected adapter, or `None` after a loud skip when it cannot run `cfg`.
pub fn open_gpu(cfg: KernelConfig) -> Option<Gpu> {
    let gpu = match gpu_env::open() {
        Ok(g) => g,
        Err(e) => {
            skip(format!("{cfg:?}: no adapter: {e}"));
            return None;
        }
    };
    if cfg.needs_subgroups()
        && let Err(e) = gpu.check_subgroups(cfg.tpi)
    {
        skip(format!("{cfg:?}: {e}"));
        return None;
    }
    eprintln!(
        "adapter: {} ({:?}), config {cfg:?}",
        gpu.info.name, gpu.info.backend
    );
    Some(gpu)
}

/// The selected adapter when it offers `need`, or `None` after a loud skip (the tests' one way to
/// skip, so CI counts it).
pub fn open_gpu_caps(what: &str, need: megamath::scheme::Caps) -> Option<Gpu> {
    let gpu = match gpu_env::open() {
        Ok(g) => g,
        Err(e) => {
            skip(format!("{what}: no adapter: {e}"));
            return None;
        }
    };
    if !gpu.caps().satisfies(need) {
        skip(format!(
            "{what}: the adapter lacks {}",
            gpu.caps().missing(need).join(" and ")
        ));
        return None;
    }
    eprintln!(
        "adapter: {} ({:?}), {what}",
        gpu.info.name, gpu.info.backend
    );
    Some(gpu)
}
