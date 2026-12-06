//! A batched runner for the generated fixed-width arithmetic functions: one candidate pair per GPU
//! invocation. It is the test vehicle for `kernel::limb_ops` and a ready API for callers whose operands
//! already sit on the host.

use super::Gpu;
use super::compute::Program;
use crate::kernel::limb_ops::{BatchOp, LimbOpsScheme, batch_kernel};

/// The most candidates one dispatch covers (65,535 workgroups of 64).
const PER_DISPATCH: usize = 65_535 * 64;

/// Applies `op` to every `(x, y)` pair and returns the results, `op.out_limbs(a_limbs, b_limbs)`
/// words each.
///
/// `xs` holds `count * a_limbs` limbs (little-endian, one operand after another) and `ys` holds
/// `count * b_limbs` (ignored by [`BatchOp::Neg`]). Signed operations read two's complement. A batch
/// larger than one dispatch is split. Errors: a scheme the adapter cannot run, an empty or ragged
/// batch, a width the generators refuse, or a device failure (see `Gpu::check_health`).
pub async fn run_batch_async(
    gpu: &Gpu,
    scheme: LimbOpsScheme,
    op: BatchOp,
    a_limbs: u32,
    b_limbs: u32,
    xs: &[u32],
    ys: &[u32],
) -> Result<Vec<u32>, String> {
    let missing = gpu.caps().missing(scheme.requires());
    if !missing.is_empty() {
        return Err(format!(
            "the {} scheme needs {}, which the adapter lacks",
            scheme.name(),
            missing.join(" and ")
        ));
    }
    let source = batch_kernel(scheme, op, a_limbs, b_limbs)?;
    let (a, b) = (a_limbs as usize, b_limbs as usize);
    if xs.is_empty() || !xs.len().is_multiple_of(a) {
        return Err(format!(
            "xs holds {} limbs, which is not a positive multiple of {a}",
            xs.len()
        ));
    }
    let count = xs.len() / a;
    let uses_y = op != BatchOp::Neg;
    if uses_y && ys.len() != count * b {
        return Err(format!(
            "ys holds {} limbs but {count} candidates of {b} limbs need {}",
            ys.len(),
            count * b
        ));
    }
    let program = Program::compile_async(gpu, "hugeint batch", source).await?;
    let r = op.out_limbs(a_limbs, b_limbs) as usize;
    let mut out = Vec::with_capacity(count * r);
    let mut start = 0;
    while start < count {
        let n = (count - start).min(PER_DISPATCH);
        let x_chunk = &xs[start * a..(start + n) * a];
        let y_chunk: &[u32] = if uses_y {
            &ys[start * b..(start + n) * b]
        } else {
            &[]
        };
        let groups = n.div_ceil(64) as u32;
        out.extend(
            program
                .run_async(gpu, &[n as u32], &[x_chunk, y_chunk], n * r, groups)
                .await?,
        );
        start += n;
    }
    Ok(out)
}
