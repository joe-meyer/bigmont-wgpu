//! The `Fermat` method of the primality problem on both executors, against the exact reference.

mod common;

use megamath::Error;
use megamath::executor::Executor;
use megamath::kernel::{KernelConfig, Variant};
use megamath::policy::AnyPrimalityTest;
use megamath::primality::{Fermat, PrimalityTest, Verdict};
use megamath_support::{XorShift64, fermat_base2, random_odd_modulus, random_prp};
use num_bigint::BigUint;
use num_traits::One;
use std::sync::Arc;

/// Odd numbers of mixed bit lengths, composites and probable primes interleaved, so a method that
/// groups by length must put the answers back in order.
fn mixed_batch() -> Vec<BigUint> {
    let mut rng = XorShift64::new(0xFE12_AA01);
    let mut ns = vec![
        BigUint::from(3u32),
        BigUint::from(5u32),
        BigUint::from(9u32),
    ];
    for round in 0..4 {
        for bits in [64u32, 200, 500, 1019] {
            ns.push(random_odd_modulus(&mut rng, bits));
            if round % 2 == 0 {
                ns.push(random_prp(&mut rng, bits));
            }
        }
    }
    // 2^127 - 1 is prime; 2^128 - 1 is composite (and odd).
    ns.push((BigUint::one() << 127) - 1u32);
    ns.push((BigUint::one() << 128) - 1u32);
    ns
}

fn expected(ns: &[BigUint]) -> Vec<bool> {
    ns.iter().map(fermat_base2).collect()
}

fn passes(v: &[Verdict]) -> Vec<bool> {
    v.iter().map(|v| v.passes()).collect()
}

#[test]
fn the_cpu_method_matches_the_reference_on_mixed_lengths() {
    let ns = mixed_batch();
    let want = expected(&ns);
    assert!(want.iter().any(|&w| w) && want.iter().any(|&w| !w));
    for threads in [0, 1, 3] {
        for gerbicz in [false, true] {
            let mut test = Fermat::cpu(threads).with_gerbicz(gerbicz);
            let got = pollster::block_on(test.verdicts(&ns)).expect("cpu verdicts");
            assert_eq!(passes(&got), want, "threads {threads}, gerbicz {gerbicz}");
            if !gerbicz {
                assert!(got.iter().all(|v| *v != Verdict::Retest));
            }
        }
    }
    let mut test = Fermat::cpu(0);
    assert!(
        pollster::block_on(test.verdicts(&[]))
            .expect("empty batch")
            .is_empty()
    );
}

#[test]
fn numbers_that_are_even_or_below_three_are_refused_with_their_index() {
    for bad in [0u32, 1, 2, 4, 100] {
        let ns = vec![BigUint::from(7u32), BigUint::from(bad)];
        let mut test = Fermat::cpu(1);
        let err = pollster::block_on(test.verdicts(&ns)).expect_err("an invalid number");
        assert!(matches!(err, Error::Invalid(_)), "{bad}: {err:?}");
        assert!(!err.is_device());
        assert!(err.to_string().contains("number 1"), "{err}");
    }
}

#[test]
fn any_primality_test_runs_the_method_it_holds() {
    let ns = mixed_batch();
    let mut any: AnyPrimalityTest = Fermat::cpu(2).into();
    let got = pollster::block_on(any.verdicts(&ns)).expect("any");
    assert_eq!(passes(&got), expected(&ns));
}

#[test]
fn an_executor_value_builds_the_method_and_a_gpu_executor_needs_its_device() {
    let cpu = Fermat::on(Executor::Cpu { threads: 3 }, None).expect("cpu needs no device");
    assert_eq!(cpu.executor(), Executor::Cpu { threads: 3 });
    let shape = KernelConfig::new(8, 64, Variant::Unrolled);
    let err = Fermat::on(Executor::Gpu(shape), None)
        .err()
        .expect("a GPU executor without a device");
    assert!(matches!(err, Error::Invalid(_)), "{err:?}");
    let Some(gpu) = common::open_gpu(shape) else {
        return;
    };
    let on = Fermat::on(Executor::Gpu(shape), Some(Arc::new(gpu))).expect("gpu executor");
    assert_eq!(on.executor(), Executor::Gpu(shape));
}

#[test]
fn the_gpu_method_matches_the_reference_keeps_the_order_and_reuses_its_runners() {
    let shape = KernelConfig::new(8, 64, Variant::Unrolled);
    let Some(gpu) = common::open_gpu(shape) else {
        return;
    };
    let gpu = Arc::new(gpu);
    let ns = mixed_batch();
    let want = expected(&ns);
    for gerbicz in [false, true] {
        // A small capacity makes the larger groups span several dispatches.
        let mut test = Fermat::gpu(gpu.clone(), shape)
            .with_capacity(5)
            .with_gerbicz(gerbicz);
        let got = pollster::block_on(test.verdicts(&ns)).expect("gpu verdicts");
        assert_eq!(passes(&got), want, "gerbicz {gerbicz}");
        // The second call builds no runner and compiles nothing.
        let compiled = gpu.compile_counts();
        let again = pollster::block_on(test.verdicts(&ns)).expect("second call");
        assert_eq!(again, got, "gerbicz {gerbicz}: the same batch twice");
        assert_eq!(gpu.compile_counts(), compiled, "gerbicz {gerbicz}");
        // A subset in another order is answered in that order.
        let picked: Vec<BigUint> = ns.iter().rev().step_by(3).cloned().collect();
        let got = pollster::block_on(test.verdicts(&picked)).expect("subset");
        assert_eq!(
            passes(&got),
            expected(&picked),
            "gerbicz {gerbicz}: a subset"
        );
    }
    assert!(
        gpu.compile_counts().iter().all(|&(_, _, n)| n == 1),
        "a kernel was compiled twice: {:?}",
        gpu.compile_counts()
    );
}

#[test]
fn the_gpu_method_refuses_invalid_numbers_before_touching_the_device() {
    let shape = KernelConfig::new(8, 64, Variant::Unrolled);
    let Some(gpu) = common::open_gpu(shape) else {
        return;
    };
    let gpu = Arc::new(gpu);
    let mut test = Fermat::gpu(gpu.clone(), shape);
    let err = pollster::block_on(test.verdicts(&[BigUint::from(10u32)])).expect_err("even");
    assert!(matches!(err, Error::Invalid(_)), "{err:?}");
    assert!(gpu.compile_counts().is_empty(), "nothing was compiled");
}

#[test]
fn a_destroyed_device_is_a_device_error_and_a_healthy_rejection_is_not() {
    let shape = KernelConfig::new(8, 64, Variant::Unrolled);
    let Some(gpu) = common::open_gpu(shape) else {
        return;
    };
    let gpu = Arc::new(gpu);
    assert_eq!(
        Error::classify(&gpu, "the shader was rejected".into()),
        Error::Failed("the shader was rejected".into())
    );
    assert!(Error::classify(&gpu, "device lost: gone".into()).is_device());

    let ns = mixed_batch();
    let mut test = Fermat::gpu(gpu.clone(), shape);
    pollster::block_on(test.verdicts(&ns)).expect("healthy");
    gpu.device.destroy();
    let err = pollster::block_on(test.verdicts(&ns)).expect_err("a destroyed device must fail");
    assert!(err.is_device(), "{err:?}");
    assert!(err.to_string().contains("device lost"), "{err}");
    // A method built on the dead device cannot start either.
    let mut fresh = Fermat::gpu(gpu.clone(), shape);
    let err = pollster::block_on(fresh.verdicts(&ns)).expect_err("a fresh method on a dead device");
    assert!(err.is_device(), "{err:?}");
}

#[test]
fn the_tuned_method_picks_a_shape_remembers_it_and_matches_the_reference() {
    use megamath::tune::{self, Cache, MemoryCache, SchemeChoice};
    let shape = KernelConfig::new(8, 64, Variant::Unrolled);
    let Some(gpu) = common::open_gpu(shape) else {
        return;
    };
    let gpu = Arc::new(gpu);
    let cache = MemoryCache::new();
    let mut test = pollster::block_on(Fermat::tuned(gpu.clone(), 255, Some(&cache as &dyn Cache)))
        .expect("tuned");
    let Executor::Gpu(chosen) = test.executor() else {
        panic!("a tuned GPU method runs on the GPU");
    };
    assert!(
        cache
            .lookup(&tune::cache_key(&gpu, 255, SchemeChoice::Auto))
            .is_some(),
        "the winner is remembered"
    );
    // Numbers of several lengths, not only the tuned one: the shape is applied at each length.
    let ns = mixed_batch();
    let got = pollster::block_on(test.verdicts(&ns)).expect("verdicts");
    assert_eq!(passes(&got), expected(&ns), "{chosen:?}");
    // A second tuning is served from the cache and picks the same shape.
    let again =
        pollster::block_on(Fermat::tuned(gpu, 255, Some(&cache as &dyn Cache))).expect("again");
    assert_eq!(again.executor(), test.executor());
}
