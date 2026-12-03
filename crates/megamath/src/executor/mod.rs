//! Where work runs: the CPU executor ([`cpu`]) and the GPU executor ([`gpu`]: adapter selection and
//! device setup, the squaring-chain harness, and the Fermat [`gpu::runner`]).

pub mod cpu;
pub mod gpu;

use crate::kernel::KernelConfig;

/// Where a method runs: a value, which is what the tuner chooses. The GPU executor names a kernel
/// *shape* ([`KernelConfig`]); the device it runs on is passed separately
/// ([`crate::primality::Fermat::on`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Executor {
    /// `threads` CPU workers; `0` is every core (one inline thread on wasm32).
    Cpu {
        /// How many workers; `0` means every core.
        threads: usize,
    },
    /// The GPU, with this kernel configuration.
    Gpu(KernelConfig),
}
