//! Data: numbers going in and outcomes coming out, as bytes.
//!
//! Two encoded types, with no filesystem anywhere (shells read and write files; a browser page
//! holds the bytes):
//!
//! - [`Batch`]: the numbers and, optionally, their group boundaries, in one value and one encoding,
//!   stored as little-endian limb words in an arithmetic's layout, so loading onto a device is close
//!   to a straight copy.
//! - [`Results`]: one outcome per number, linked to its batch by the batch's [`Batch::hash`], so
//!   results can never be paired with the wrong input. `Skipped` and `Failed` are statuses next to the
//!   problem's own outcomes, which a [`Codebook`] maps to and from a code (`primality/v1` for
//!   [`crate::primality::Verdict`]).
//!
//! # The container
//!
//! Both start with the same 16 bytes, all integers little-endian:
//!
//! | Bytes | Meaning |
//! |---|---|
//! | 0..8 | the magic `MEGAMATH` |
//! | 8..10 | the format version (`1`) |
//! | 10..12 | the record kind: `1` batch, `2` results |
//! | 12..16 | reserved, zero |
//!
//! then the kind's fixed fields, then a 32-byte BLAKE3 checksum of everything before it and of the
//! body, then the body.
//!
//! A batch's fixed fields are `limb_bits` (`u32`: 13 or 32), `limbs` per number (`u32`, at least 1),
//! `count` (`u64`) and `group_count` (`u64`, 0 for none). Its body is `count * limbs` `u32` limb words
//! (each number zero-padded to `limbs`), then `group_count` `u32` group sizes that sum to `count`.
//!
//! A results record's fixed fields are the 16-byte NUL-padded codebook id, the 32-byte hash of the
//! batch it answers and `count` (`u64`). Its body is one code byte per number.
//!
//! Decoding checks every length before it allocates and the checksum before it returns, so a
//! truncated, padded, hostile or corrupted input is an [`Error::Invalid`], never a panic or an
//! enormous allocation.

mod batch;
mod results;

pub use batch::Batch;
pub use results::{Codebook, Entry, FAILED, Results, SKIPPED};

use crate::error::Error;

/// The first eight bytes of every record.
pub const MAGIC: [u8; 8] = *b"MEGAMATH";
/// The format version this code reads and writes.
pub const VERSION: u16 = 1;

/// Length of the common prefix: magic, version, kind, reserved.
const PREFIX: usize = 16;
/// Length of the checksum.
const CHECKSUM: usize = 32;

/// The record kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Batch = 1,
    Results = 2,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

/// The common prefix for `kind`.
fn prefix(kind: Kind) -> Vec<u8> {
    let mut v = Vec::with_capacity(PREFIX + 64);
    v.extend_from_slice(&MAGIC);
    v.extend_from_slice(&VERSION.to_le_bytes());
    v.extend_from_slice(&(kind as u16).to_le_bytes());
    v.extend_from_slice(&0u32.to_le_bytes());
    v
}

/// `head`, its checksum, then `body`: the checksum covers `head` and `body`.
fn seal(head: Vec<u8>, body: &[u8]) -> Vec<u8> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&head);
    hasher.update(body);
    let sum = hasher.finalize();
    let mut out = head;
    out.extend_from_slice(sum.as_bytes());
    out.extend_from_slice(body);
    out
}

/// Splits `raw` into the fixed fields (`fixed` bytes after the prefix) and the rest after checking
/// the magic, the version and the kind. The fixed fields are returned without the prefix.
fn open(raw: &[u8], kind: Kind, fixed: usize) -> Result<&[u8], Error> {
    if raw.len() < PREFIX || raw[..8] != MAGIC {
        return Err(invalid("not a MEGAMATH file (bad magic)"));
    }
    let version = u16::from_le_bytes([raw[8], raw[9]]);
    if version != VERSION {
        return Err(invalid(format!(
            "unsupported MEGAMATH format version {version} (this reads version {VERSION})"
        )));
    }
    let found = u16::from_le_bytes([raw[10], raw[11]]);
    if found != kind as u16 {
        return Err(invalid(format!(
            "MEGAMATH record kind {found}, expected {} ({kind:?})",
            kind as u16
        )));
    }
    if raw[12..16] != [0; 4] {
        return Err(invalid("reserved header bytes are not zero"));
    }
    if raw.len() < PREFIX + fixed + CHECKSUM {
        return Err(invalid(format!(
            "truncated: {} bytes, shorter than the {}-byte header",
            raw.len(),
            PREFIX + fixed + CHECKSUM
        )));
    }
    Ok(&raw[PREFIX..PREFIX + fixed])
}

/// `Ok` when the checksum stored after the first `head_len` bytes of `raw` matches `raw` without it.
/// Returns the body.
fn verify(raw: &[u8], head_len: usize) -> Result<&[u8], Error> {
    let (head, rest) = raw.split_at(head_len);
    let (stored, body) = rest.split_at(CHECKSUM);
    let mut hasher = blake3::Hasher::new();
    hasher.update(head);
    hasher.update(body);
    if hasher.finalize().as_bytes() != stored {
        return Err(invalid("checksum mismatch: the data is corrupted"));
    }
    Ok(body)
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}
