//! The items most programs need, in one `use`.
//!
//! ```
//! use megamath::prelude::*;
//! ```
//!
//! Only names that are unambiguous at the crate root are here: `policy::Options` and
//! `policy::Report` stay in [`crate::policy`], and the kernel generators stay in [`crate::kernel`].

pub use crate::error::Error;
pub use crate::executor::Executor;
pub use crate::executor::gpu::{AdapterSelector, Gpu};
pub use crate::io::{Batch, Entry, Results};
pub use crate::kernel::KernelConfig;
pub use crate::observe::{Event, Observer, Silent};
pub use crate::policy::{Backend, Hybrid};
pub use crate::primality::{
    AnyPrimalityTest, Fermat, FirstHit, PrimalityTest, PrimalityV1, Verdict,
};
pub use crate::schedule::{Search, WavePlan};
pub use crate::tune::{Cache, MemoryCache, SchemeChoice};
