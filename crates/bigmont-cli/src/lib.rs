//! Driver library for the bigmont binary.

// The tests' shared helpers (`tests/common/mod.rs`) name this crate; engine.rs includes them too.
#[cfg(test)]
extern crate self as bigmont_cli;

pub mod cache;
pub mod canary;
pub mod early_exit;
pub mod engine;
pub mod env;
pub mod formats;
pub mod log;
