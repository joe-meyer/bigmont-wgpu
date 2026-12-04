//! Portable (wgpu) Montgomery arithmetic kernels for multi-limb numbers (13-bit limbs, or 32-bit
//! limbs with u64 products where the device has int64; several lanes per number, generated WGSL)
//! and a reusable base-2 Fermat-test runner built on them.
//!
//! - [`arith`]: number representations and the arithmetic on them (the Montgomery host side).
//! - [`executor`]: where work runs: [`executor::cpu`] (threads) and [`executor::gpu`] (the device, the
//!   one-shot squaring-chain harness, and the persistent-buffer Fermat runner the `bigmont` CLI drives).
//! - [`io`]: [`io::Batch`] and [`io::Results`], numbers and outcomes as bytes.
//! - [`kernel`]: kernel configuration and WGSL generation (native and browser targets).
//! - [`ntheory`]: number-theoretic procedures (modular exponentiation, as a Fermat test).
//! - [`Error`]: why a problem-level call failed, by what the caller can do about it.
//! - [`policy`]: [`policy::Hybrid`], which decides between the GPU and the CPU (and re-checks the GPU).
//! - [`observe`]: events the library reports instead of printing (`Observer`, `Event`).
//! - [`primality`]: the primality problem: [`primality::Verdict`], the [`primality::PrimalityTest`] trait
//!   and its method [`primality::Fermat`].
//! - [`schedule`]: [`schedule::Search`], which tests groups of numbers in waves and retires a group
//!   at its first hit.
//! - [`tune`]: the autotuner (candidates, timing, the `Cache` trait, `autotune`).
//! - [`validate`]: checking a kernel configuration against known answers (`self_test`).
//!
//! The work is `async` (a browser cannot block): `Runner::new_async`, `Runner::fermat_async`,
//! `executor::gpu::run_async` and the rest. Native callers run them with `pollster::block_on`; there are no
//! blocking twins.

// The unit tests share helpers with the integration tests (`tests/common`), which name this crate.
#[cfg(test)]
extern crate self as megamath;

pub mod arith;
mod error;
pub mod executor;
pub mod io;
pub mod kernel;
mod limb32;
mod limb32sq;
pub mod ntheory;
pub mod observe;
pub mod policy;
pub mod primality;
mod reference;
pub mod schedule;
/// Limb schemes (radix-dependent host helpers) and device capabilities.
pub mod scheme;
mod signal;
pub mod tune;
mod unrolled;
mod unrolledsq;
pub mod validate;

pub use error::Error;
