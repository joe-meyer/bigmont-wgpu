//! The files the `megamath` driver reads and writes (file IO only; the formats are the library's).
//!
//! - Candidates are a [`megamath::io::Batch`] file, verdicts a [`megamath::io::Results`] file in the
//!   `primality/v1` codebook (0 composite, 1 probable prime, 2 retest, plus the statuses `Skipped` and
//!   `Failed`), linked to the candidates by the hash of the batch. Both carry a checksum.
//! - The sizes file of early-exit mode is still `G2S1` (a magic, a count and that many `u32` group
//!   sizes), and a candidate list is a text file naming candidate files.
//!
//! The older `G2C1` candidate and `G2V1` verdict files are no longer read or written; they are
//! recognised so the error can say so.

use megamath::io::{Batch, Entry, Results, SKIPPED};
use megamath::primality::{PrimalityV1, Verdict};
use megamath::scheme::LimbScheme;
use num_bigint::BigUint;
use std::path::{Path, PathBuf};

/// The verdict byte of a skipped position inside the driver: the `Skipped` status of a results file.
pub const SKIPPED_BYTE: u8 = SKIPPED;

/// The candidates of one or more files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateFile {
    /// Container width in bits: the widest file's limbs times the limb width.
    pub bits: u32,
    pub numbers: Vec<BigUint>,
    /// The hash of the batch the verdicts will be linked to: the file's own for one file, the hash of
    /// all the numbers in one 32-bit-limb batch for several.
    pub hash: [u8; 32],
}

/// A results file as the driver uses it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerdictFile {
    /// The hash of the batch the verdicts answer.
    pub batch_hash: [u8; 32],
    /// One code per candidate: 0, 1 or 2, or 254 (skipped) or 255 (failed).
    pub codes: Vec<u8>,
}

/// An error naming the file, with a hint when it is an older format.
fn describe(path: &Path, raw: &[u8], e: impl std::fmt::Display) -> String {
    let legacy = match raw.get(..4) {
        Some(b"G2C1") => Some("G2C1 candidate"),
        Some(b"G2V1") => Some("G2V1 verdict"),
        _ => None,
    };
    match legacy {
        Some(kind) => format!(
            "{}: this is a {kind} file; megamath now reads and writes MEGAMATH batch and results files (megamath::io)",
            path.display()
        ),
        None => format!("{}: {e}", path.display()),
    }
}

fn read_file(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

fn batch_bits(batch: &Batch) -> u32 {
    u32::try_from(batch.limbs_per_number())
        .unwrap_or(u32::MAX)
        .saturating_mul(batch.scheme().limb_bits())
}

pub fn read_candidates(path: &Path) -> Result<CandidateFile, String> {
    let raw = read_file(path)?;
    let batch = Batch::decode(&raw).map_err(|e| describe(path, &raw, e))?;
    Ok(CandidateFile {
        bits: batch_bits(&batch),
        hash: batch.hash(),
        numbers: batch.numbers(),
    })
}

/// Reads every file of `paths` (all candidate batches) as one candidate array, the files
/// concatenated in the order given. Errors name the offending file.
pub fn read_candidate_files(paths: &[PathBuf]) -> Result<CandidateFile, String> {
    let (first, rest) = paths
        .split_first()
        .ok_or_else(|| "no candidate files given".to_string())?;
    let mut all = read_candidates(first)?;
    if rest.is_empty() {
        return Ok(all);
    }
    for p in rest {
        let next = read_candidates(p)?;
        all.bits = all.bits.max(next.bits);
        all.numbers.extend(next.numbers);
    }
    all.hash = candidates_hash(&all.numbers);
    Ok(all)
}

/// Reads a text file listing one path per line: trailing `\r`, `\n` and spaces are stripped, empty
/// lines skipped; leading spaces are kept. The file must be UTF-8. Errors if the file cannot be
/// read or lists no path.
pub fn read_bin_list(path: &Path) -> Result<Vec<PathBuf>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let text = String::from_utf8(raw)
        .map_err(|_| format!("{}: list file is not valid UTF-8", path.display()))?;
    let paths: Vec<PathBuf> = text
        .split('\n')
        .map(|l| l.trim_end_matches(['\r', ' ']))
        .filter(|l| !l.is_empty())
        .map(PathBuf::from)
        .collect();
    if paths.is_empty() {
        return Err(format!(
            "{}: list file names no candidate files",
            path.display()
        ));
    }
    Ok(paths)
}

/// `"G2S1"` read as a little-endian `u32`.
pub const SIZES_MAGIC: u32 = 0x3153_3247;

/// Reads a `G2S1` sizes file: magic `u32`, entry count `u32`, then that many `u32` counts, all
/// little-endian. The file must hold at least the declared entries (checked before anything is
/// allocated); bytes after them are ignored.
pub fn read_sizes(path: &Path) -> Result<Vec<u32>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let bad = |e: String| format!("{}: {e}", path.display());
    if raw.len() < 8 {
        return Err(bad(format!(
            "sizes file is {} bytes, shorter than its 8-byte header",
            raw.len()
        )));
    }
    let got = u32::from_le_bytes(raw[0..4].try_into().expect("4 bytes"));
    if got != SIZES_MAGIC {
        return Err(bad(format!(
            "sizes file has magic {got:#010x}, expected {SIZES_MAGIC:#010x}"
        )));
    }
    let nk = u32::from_le_bytes(raw[4..8].try_into().expect("4 bytes"));
    let body = (raw.len() - 8) as u64;
    let need = u64::from(nk) * 4; // at most 2^34, no overflow; checked before any allocation
    if body < need {
        return Err(bad(format!(
            "sizes file claims {nk} entries but only has {body} bytes after the header"
        )));
    }
    // Bytes after the declared entries are ignored.
    let end = 8 + usize::try_from(need).expect("need <= body, which is a usize");
    Ok(raw[8..end]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}

/// Writes a `G2S1` sizes file to `path` (used to build test inputs).
pub fn write_sizes(path: &Path, sizes: &[u32]) -> Result<(), String> {
    let nk = u32::try_from(sizes.len())
        .map_err(|_| format!("{} sizes do not fit a G2S1 file", sizes.len()))?;
    let mut out = Vec::with_capacity(8 + sizes.len() * 4);
    out.extend_from_slice(&SIZES_MAGIC.to_le_bytes());
    out.extend_from_slice(&nk.to_le_bytes());
    for s in sizes {
        out.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, out).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// The hash [`write_candidates`] gives a file of `numbers`, which is also the hash a run over several
/// files links its verdicts to.
pub fn candidates_hash(numbers: &[BigUint]) -> [u8; 32] {
    Batch::from_numbers(numbers, LimbScheme::Limb32).hash()
}

/// Writes a candidate file: `numbers` as a batch of 32-bit limbs, each padded to the widest.
pub fn write_candidates(path: &Path, numbers: &[BigUint]) -> Result<(), String> {
    let batch = Batch::from_numbers(numbers, LimbScheme::Limb32);
    std::fs::write(path, batch.encode())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

pub fn read_verdicts(path: &Path) -> Result<VerdictFile, String> {
    let raw = read_file(path)?;
    let results = Results::decode(&raw).map_err(|e| describe(path, &raw, e))?;
    if results.codebook() != "primality/v1" {
        return Err(format!(
            "{}: these results use codebook {:?}, not \"primality/v1\"",
            path.display(),
            results.codebook()
        ));
    }
    Ok(VerdictFile {
        batch_hash: results.batch_hash(),
        codes: results.codes().to_vec(),
    })
}

/// Writes the results file to `<path>.tmp` and renames it over `path`, so readers never see a
/// partial file. `verdicts` are verdict bytes (0, 1, 2) or [`SKIPPED_BYTE`] for a position never
/// tested; `batch_hash` is the hash of the candidates they answer.
pub fn write_verdicts(path: &Path, batch_hash: [u8; 32], verdicts: &[u8]) -> Result<(), String> {
    let entries = verdicts
        .iter()
        .map(|&v| match v {
            0 => Ok(Entry::Done(Verdict::Composite)),
            1 => Ok(Entry::Done(Verdict::ProbablePrime)),
            2 => Ok(Entry::Done(Verdict::Retest)),
            SKIPPED_BYTE => Ok(Entry::Skipped),
            other => Err(format!("verdict byte {other} cannot be written")),
        })
        .collect::<Result<Vec<_>, String>>()?;
    let out = Results::new::<PrimalityV1>(batch_hash, entries).encode();
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, out).map_err(|e| {
        let _ = std::fs::remove_file(&tmp); // a failed write can leave a partial file
        format!("cannot write {}: {e}", tmp.display())
    })?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("cannot rename {} to {}: {e}", tmp.display(), path.display())
    })
}
