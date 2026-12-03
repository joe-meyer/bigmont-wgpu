//! Portable (wgpu) Montgomery arithmetic kernels for multi-limb numbers (13-bit limbs, or 32-bit
//! limbs with u64 products where the device has int64; several lanes per number, generated WGSL)
//! and a reusable base-2 Fermat-test runner built on them.
//!
//! - [`arith`]: number representations and the arithmetic on them (the Montgomery host side).
//! - [`executor`]: where work runs (today the CPU executor; the GPU side moves here next).
//! - [`gpu`]: adapter selection and device setup, plus the one-shot squaring-chain harness.
//! - [`kernel`]: kernel configuration and WGSL generation (native and browser targets).
//! - [`ntheory`]: number-theoretic procedures (modular exponentiation, as a Fermat test).
//! - [`observe`]: events the library reports instead of printing (`Observer`, `Event`).
//! - [`primality`]: the primality problem's answer type, [`primality::Verdict`].
//! - [`runner`]: the persistent-buffer Fermat runner the `bigmont` CLI drives.
//! - [`tune`]: the autotuner (candidates, timing, the `Cache` trait, `autotune`).
//! - [`validate`]: checking a kernel configuration against known answers (`self_test`).
//!
//! The work is `async` (a browser cannot block): `Runner::new_async`, `Runner::fermat_async`,
//! `gpu::run_async` and the rest. Native callers run them with `pollster::block_on`; there are no
//! blocking twins.

pub mod arith;
pub mod executor;
pub mod gpu;
pub mod kernel;
mod limb32;
mod limb32sq;
pub mod ntheory;
pub mod observe;
pub mod primality;
mod reference;
pub mod runner;
/// Limb schemes (radix-dependent host helpers) and device capabilities.
pub mod scheme;
mod signal;
pub mod tune;
mod unrolled;
mod unrolledsq;
pub mod validate;
