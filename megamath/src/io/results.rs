//! [`Results`]: one outcome per number, linked to the batch they answer.

use super::{CHECKSUM, Kind, PREFIX, invalid, open, prefix, seal, u64_at, verify};
use crate::error::Error;

/// The status code of a number that was never tested (its group retired first).
pub const SKIPPED: u8 = 254;
/// The status code of a number whose test failed.
pub const FAILED: u8 = 255;

/// The length of the codebook id field.
const ID_LEN: usize = 16;
/// The fixed fields of a results record after the prefix: codebook id, batch hash, count.
const FIXED: usize = ID_LEN + 32 + 8;

/// How a problem's outcomes become codes and back. Each problem supplies one
/// ([`crate::primality::PrimalityV1`]).
pub trait Codebook {
    /// The id stored in the record, at most 16 ASCII bytes (`primality/v1`).
    const ID: &'static str;
    /// The problem's outcome for one number.
    type Outcome: Copy;
    /// The code of `outcome`, below [`SKIPPED`].
    fn code(outcome: Self::Outcome) -> u8;
    /// The outcome of `code`, or `None` for a code the codebook does not define.
    fn outcome(code: u8) -> Option<Self::Outcome>;
}

/// One number's entry in a [`Results`]: the problem's outcome, or a status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry<O> {
    /// The method answered.
    Done(O),
    /// The number was never tested.
    Skipped,
    /// Testing the number failed.
    Failed,
}

impl<O> From<Option<O>> for Entry<O> {
    /// `None` is a skipped position, as in [`crate::schedule::SearchOutcome`].
    fn from(outcome: Option<O>) -> Entry<O> {
        outcome.map_or(Entry::Skipped, Entry::Done)
    }
}

/// One code per number, the codebook that explains them and the hash of the batch they answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Results {
    codebook: String,
    batch_hash: [u8; 32],
    codes: Vec<u8>,
}

impl Results {
    /// The results of the batch with hash `batch_hash`, one entry per number, in codebook `C`.
    pub fn new<C: Codebook>(
        batch_hash: [u8; 32],
        entries: impl IntoIterator<Item = Entry<C::Outcome>>,
    ) -> Results {
        debug_assert!(C::ID.len() <= ID_LEN && C::ID.is_ascii());
        let codes = entries
            .into_iter()
            .map(|e| match e {
                Entry::Done(o) => {
                    let code = C::code(o);
                    debug_assert!(code < SKIPPED, "a codebook code must be below 254");
                    code
                }
                Entry::Skipped => SKIPPED,
                Entry::Failed => FAILED,
            })
            .collect();
        Results {
            codebook: C::ID.to_string(),
            batch_hash,
            codes,
        }
    }

    /// How many numbers.
    pub fn len(&self) -> usize {
        self.codes.len()
    }

    /// Whether there are no numbers.
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    /// The id of the codebook that explains the codes.
    pub fn codebook(&self) -> &str {
        &self.codebook
    }

    /// The hash of the batch these results answer.
    pub fn batch_hash(&self) -> [u8; 32] {
        self.batch_hash
    }

    /// Whether these results answer `batch` (the hash matches and the counts agree).
    pub fn is_for(&self, batch: &super::Batch) -> bool {
        self.batch_hash == batch.hash() && self.codes.len() == batch.len()
    }

    /// The raw codes.
    pub fn codes(&self) -> &[u8] {
        &self.codes
    }

    /// The entries, read with codebook `C`. `Err` when the record was written with another codebook
    /// or holds a code `C` does not define.
    pub fn entries<C: Codebook>(&self) -> Result<Vec<Entry<C::Outcome>>, Error> {
        if self.codebook != C::ID {
            return Err(invalid(format!(
                "these results use codebook {:?}, not {:?}",
                self.codebook,
                C::ID
            )));
        }
        self.codes
            .iter()
            .enumerate()
            .map(|(i, &code)| match code {
                SKIPPED => Ok(Entry::Skipped),
                FAILED => Ok(Entry::Failed),
                _ => C::outcome(code).map(Entry::Done).ok_or_else(|| {
                    invalid(format!(
                        "number {i}: code {code} is not in codebook {:?}",
                        C::ID
                    ))
                }),
            })
            .collect()
    }

    /// The bytes of these results.
    pub fn encode(&self) -> Vec<u8> {
        let mut head = prefix(Kind::Results);
        let mut id = [0u8; ID_LEN];
        let bytes = self.codebook.as_bytes();
        id[..bytes.len().min(ID_LEN)].copy_from_slice(&bytes[..bytes.len().min(ID_LEN)]);
        head.extend_from_slice(&id);
        head.extend_from_slice(&self.batch_hash);
        head.extend_from_slice(&(self.codes.len() as u64).to_le_bytes());
        seal(head, &self.codes)
    }

    /// The results `raw` encodes. `Err` ([`Error::Invalid`]) when it is not a valid results record
    /// (the same checks as [`super::Batch::decode`]).
    pub fn decode(raw: &[u8]) -> Result<Results, Error> {
        let fixed = open(raw, Kind::Results, FIXED)?;
        let id = &fixed[..ID_LEN];
        let end = id.iter().position(|&b| b == 0).unwrap_or(ID_LEN);
        if !id[end..].iter().all(|&b| b == 0) || !id[..end].is_ascii() {
            return Err(invalid("the codebook id is not NUL-padded ASCII"));
        }
        let codebook = String::from_utf8(id[..end].to_vec()).expect("checked ASCII");
        let batch_hash: [u8; 32] = fixed[ID_LEN..ID_LEN + 32].try_into().expect("32 bytes");
        let count = u64_at(fixed, ID_LEN + 32);
        let available = (raw.len() - PREFIX - FIXED - CHECKSUM) as u64;
        if count != available {
            return Err(invalid(format!(
                "the header claims {count} results, which does not match the {available}-byte body"
            )));
        }
        let body = verify(raw, PREFIX + FIXED)?;
        Ok(Results {
            codebook,
            batch_hash,
            codes: body.to_vec(),
        })
    }
}
