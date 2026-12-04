//! The library's error type for the problem-level API ([`crate::primality::PrimalityTest`]).
//!
//! The lower layers (`executor::gpu`, `tune`, `validate`) still report `String`s; the problem
//! level classifies them once, at its boundary, into what a caller acts on: reopen the device,
//! fix the request, or fall back.

use crate::executor::gpu::{Gpu, is_device_error};
use std::fmt;

/// Why a call failed, by what the caller can do about it.
///
/// More kinds may be added, so a `match` outside this crate needs a wildcard arm.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The device itself failed: it was lost, a wait timed out, or wgpu reported an uncaptured
    /// error. Nothing of the call is kept; open a new [`Gpu`] and start again.
    Device(String),
    /// The request cannot be answered as given: a number that is even or below 3, a missing
    /// device. Retrying the same request fails the same way.
    Invalid(String),
    /// The call failed for another reason (a kernel the device rejects, a buffer that does not
    /// fit). The device is still healthy; the method that failed is not usable for this input
    /// and a caller may fall back to another executor.
    Failed(String),
}

impl Error {
    /// Classifies `message`, returned by a call on `gpu`: a device failure when the device is no
    /// longer healthy or the message describes one ([`is_device_error`]), otherwise
    /// [`Error::Failed`].
    pub fn classify(gpu: &Gpu, message: String) -> Error {
        if gpu.check_health().is_err() || is_device_error(&message) {
            Error::Device(message)
        } else {
            Error::Failed(message)
        }
    }

    /// Whether the device itself failed (see [`Error::Device`]).
    pub fn is_device(&self) -> bool {
        matches!(self, Error::Device(_))
    }

    /// The description, without the kind.
    pub fn message(&self) -> &str {
        match self {
            Error::Device(m) | Error::Invalid(m) | Error::Failed(m) => m,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for Error {}
