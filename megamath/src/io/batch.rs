//! [`Batch`]: numbers, and optionally their groups, as one encoded value.

use super::{CHECKSUM, Kind, PREFIX, invalid, open, prefix, seal, u32_at, u64_at, verify};
use crate::error::Error;
use crate::scheme::LimbScheme;
use num_bigint::BigUint;

/// The fixed fields of a batch after the prefix: limb bits, limbs per number, count, group count.
const FIXED: usize = 4 + 4 + 8 + 8;

/// Numbers in an arithmetic's limb layout, and optionally the sizes of the consecutive groups they
/// fall into. See the [module docs](super) for the encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    scheme: LimbScheme,
    limbs: u32,
    count: usize,
    /// `count * limbs` limb words, number after number.
    words: Vec<u32>,
    groups: Option<Vec<u32>>,
}

impl Batch {
    /// The numbers in `scheme`'s limbs, each zero-padded to the widest one's limb count (at least 1).
    pub fn from_numbers(numbers: &[BigUint], scheme: LimbScheme) -> Batch {
        let widest = numbers.iter().map(BigUint::bits).max().unwrap_or(0);
        let limbs = widest.div_ceil(u64::from(scheme.limb_bits())).max(1);
        // A number of more than 2^32 limbs cannot be held in memory anyway.
        let limbs = u32::try_from(limbs).unwrap_or(u32::MAX);
        let mut words = Vec::with_capacity(numbers.len().saturating_mul(limbs as usize));
        for n in numbers {
            scheme.pack_into(n, limbs as usize, &mut words);
        }
        Batch {
            scheme,
            limbs,
            count: numbers.len(),
            words,
            groups: None,
        }
    }

    /// This batch with its numbers split into consecutive groups of `sizes`. `Err` when the sizes do
    /// not sum to [`Batch::len`].
    pub fn with_groups(mut self, sizes: Vec<u32>) -> Result<Batch, Error> {
        let sum: u64 = sizes.iter().map(|&s| u64::from(s)).sum();
        if sum != self.count as u64 {
            return Err(invalid(format!(
                "group sizes sum {sum} != count {}",
                self.count
            )));
        }
        self.groups = Some(sizes);
        Ok(self)
    }

    /// How many numbers.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether there are no numbers.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The limb layout the numbers are stored in.
    pub fn scheme(&self) -> LimbScheme {
        self.scheme
    }

    /// Limbs per number (every number is padded to this).
    pub fn limbs_per_number(&self) -> usize {
        self.limbs as usize
    }

    /// The limb words, `len() * limbs_per_number()` of them, number after number.
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// The group sizes, if the batch has groups.
    pub fn groups(&self) -> Option<&[u32]> {
        self.groups.as_deref()
    }

    /// The numbers.
    pub fn numbers(&self) -> Vec<BigUint> {
        if self.count == 0 {
            return Vec::new();
        }
        self.words
            .chunks(self.limbs as usize)
            .map(|limbs| self.scheme.unpack(limbs))
            .collect()
    }

    /// The bytes of this batch.
    pub fn encode(&self) -> Vec<u8> {
        let mut head = prefix(Kind::Batch);
        head.extend_from_slice(&self.scheme.limb_bits().to_le_bytes());
        head.extend_from_slice(&self.limbs.to_le_bytes());
        head.extend_from_slice(&(self.count as u64).to_le_bytes());
        let groups = self.groups.as_deref().unwrap_or(&[]);
        head.extend_from_slice(&(groups.len() as u64).to_le_bytes());
        let mut body = Vec::with_capacity((self.words.len() + groups.len()) * 4);
        for w in self.words.iter().chain(groups) {
            body.extend_from_slice(&w.to_le_bytes());
        }
        seal(head, &body)
    }

    /// The batch `raw` encodes. `Err` ([`Error::Invalid`]) when it is not a valid batch record: bad
    /// magic, an unknown version, another record kind, a length that does not match its header, a
    /// limb out of range for its width, groups that do not sum to the count, or a checksum mismatch.
    pub fn decode(raw: &[u8]) -> Result<Batch, Error> {
        let fixed = open(raw, Kind::Batch, FIXED)?;
        let limb_bits = u32_at(fixed, 0);
        let scheme = LimbScheme::ALL
            .iter()
            .copied()
            .find(|s| s.limb_bits() == limb_bits)
            .ok_or_else(|| invalid(format!("unsupported limb width {limb_bits}")))?;
        let limbs = u32_at(fixed, 4);
        if limbs == 0 {
            return Err(invalid("a batch has at least one limb per number"));
        }
        let count = u64_at(fixed, 8);
        let group_count = u64_at(fixed, 16);
        // Every size is checked against the real length before anything is allocated.
        let body_len = u64::from(limbs)
            .checked_mul(count)
            .and_then(|w| w.checked_add(group_count))
            .and_then(|w| w.checked_mul(4));
        let available = (raw.len() - PREFIX - FIXED - CHECKSUM) as u64;
        if body_len != Some(available) {
            return Err(invalid(format!(
                "the header claims {count} numbers of {limbs} limbs and {group_count} groups, which does not match the {available}-byte body"
            )));
        }
        let count = usize::try_from(count).expect("count * limbs * 4 is at most the body length");
        let body = verify(raw, PREFIX + FIXED)?;
        let number_words = count * limbs as usize;
        let mut words: Vec<u32> = body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let groups = words.split_off(number_words);
        if limb_bits < 32 && words.iter().any(|&w| w >> limb_bits != 0) {
            return Err(invalid(format!(
                "a limb word does not fit its {limb_bits}-bit width"
            )));
        }
        let mut batch = Batch {
            scheme,
            limbs,
            count,
            words,
            groups: None,
        };
        if group_count > 0 {
            batch = batch.with_groups(groups)?;
        }
        Ok(batch)
    }

    /// The hash that identifies this batch: the checksum of its encoding. [`super::Results`] carry
    /// it to say which batch they answer.
    pub fn hash(&self) -> [u8; 32] {
        let encoded = self.encode();
        let at = PREFIX + FIXED;
        encoded[at..at + CHECKSUM].try_into().expect("32 bytes")
    }
}
