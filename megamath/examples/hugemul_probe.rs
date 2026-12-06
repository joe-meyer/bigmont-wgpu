//! Times the multiply methods against each other: CPU schoolbook, CPU Karatsuba, the CPU transform and
//! the GPU transform, for operands of 2^k limbs each. Prints the best of a few runs per cell; the
//! crossovers in `arith::hugeint::Thresholds` come from a run of this on one machine.
//!
//!   cargo run --release -p megamath --example hugemul_probe
//!   MEGAMATH_ADAPTER=llvmpipe MEGAMATH_BACKEND=Vulkan cargo run --release -p megamath --example hugemul_probe

#[path = "../tests/common/gpu_env.rs"]
mod gpu_env;

use megamath::arith::hugeint::limbs::mul as schoolbook;
use megamath::arith::hugeint::{karatsuba, ntt};
use megamath::executor::gpu::hugemul::HugeMul;
use std::time::Instant;

fn limbs(n: usize, seed: u64) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 32) as u32
        })
        .collect()
}

/// The best time in milliseconds of `f` over runs that total at least `budget` seconds (at least 2).
fn best_ms(budget: f64, mut f: impl FnMut()) -> f64 {
    let mut best = f64::MAX;
    let (start, mut runs) = (Instant::now(), 0);
    while runs < 2 || start.elapsed().as_secs_f64() < budget {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
        runs += 1;
        if runs >= 200 {
            break;
        }
    }
    best
}

fn main() {
    let gpu = gpu_env::open().ok();
    let gpu_mul = gpu.as_ref().and_then(|g| {
        pollster::block_on(HugeMul::new_async(g))
            .ok()
            .map(|m| (g, m))
    });
    match &gpu {
        Some(g) => println!(
            "adapter: {} (huge multiply on the GPU: {})",
            g.describe(),
            gpu_mul.is_some()
        ),
        None => println!("no adapter: CPU columns only"),
    }
    println!(
        "limbs each | schoolbook ms | karatsuba cutoff 32 / 64 / 128 ms | cpu ntt ms | gpu ntt ms"
    );
    for k in 5..=22 {
        let n = 1usize << k;
        let (a, b) = (limbs(n, 1), limbs(n, 2));
        let school = (k <= 14).then(|| best_ms(0.2, || drop(schoolbook(&a, &b))));
        let kara = [32, 64, 128]
            .map(|cutoff| (k <= 20).then(|| best_ms(0.2, || drop(karatsuba::mul(&a, &b, cutoff)))));
        let cpu = (k <= 22).then(|| best_ms(0.2, || drop(ntt::try_mul(&a, &b).unwrap())));
        let on_gpu = gpu_mul.as_ref().and_then(|(g, m)| {
            (2 * n <= HugeMul::max_product_limbs(g)).then(|| {
                best_ms(0.2, || {
                    drop(pollster::block_on(m.mul_limbs_async(g, &a, &b)).unwrap())
                })
            })
        });
        let cell = |v: Option<f64>| v.map_or("-".to_string(), |ms| format!("{ms:.3}"));
        println!(
            "2^{k:<2} {n:>9} | {:>13} | {:>9} {:>9} {:>9} | {:>10} | {:>10}",
            cell(school),
            cell(kara[0]),
            cell(kara[1]),
            cell(kara[2]),
            cell(cpu),
            cell(on_gpu)
        );
    }
    if let Some((g, m)) = &gpu_mul {
        let n = 10_381_026;
        let (a, b) = (limbs(n, 3), limbs(n, 4));
        let ms = best_ms(1.0, || {
            drop(pollster::block_on(m.mul_limbs_async(g, &a, &b)).unwrap())
        });
        println!("1e8 decimal digits ({n} limbs each) on the GPU: {ms:.1} ms");
    }
}
