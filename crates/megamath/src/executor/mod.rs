//! Where work runs: the CPU executor ([`cpu`]) and the GPU executor ([`gpu`]: adapter selection and
//! device setup, the squaring-chain harness, and the Fermat [`gpu::runner`]).

pub mod cpu;
pub mod gpu;
