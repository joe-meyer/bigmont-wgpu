mod common;
use megamath::executor::gpu::compute::Program;
use megamath::scheme::Caps;

/// binding 0 params {count, add}, 1 input, 2 output.
const DOUBLE: &str = r#"
struct P { count: u32, add: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> xs: array<u32>;
@group(0) @binding(2) var<storage, read_write> ys: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < p.count) { ys[i] = xs[i] * 2u + p.add; }
}
"#;

#[test]
fn runs_generated_source_over_caller_buffers() {
    let Some(gpu) = common::open_gpu_caps("compute helper", Caps::default()) else {
        return;
    };
    pollster::block_on(async {
        let program = Program::compile_async(&gpu, "double", DOUBLE.to_string())
            .await
            .expect("compile");
        let xs: Vec<u32> = (0..1000).collect();
        let out = program
            .run_async(&gpu, &[xs.len() as u32, 7], &[&xs], xs.len(), 16)
            .await
            .expect("run");
        assert_eq!(out.len(), 1000);
        for (i, y) in out.iter().enumerate() {
            assert_eq!(*y, 2 * i as u32 + 7, "element {i}");
        }
    });
}

#[test]
fn a_shader_that_does_not_compile_is_an_error_not_a_panic() {
    let Some(gpu) = common::open_gpu_caps("compute helper", Caps::default()) else {
        return;
    };
    let err = pollster::block_on(Program::compile_async(
        &gpu,
        "bad",
        "this is not wgsl".to_string(),
    ))
    .err()
    .expect("must be an error");
    assert!(!err.is_empty());
}

#[test]
fn the_workgroup_count_is_checked() {
    let Some(gpu) = common::open_gpu_caps("compute helper", Caps::default()) else {
        return;
    };
    pollster::block_on(async {
        let program = Program::compile_async(&gpu, "double", DOUBLE.to_string())
            .await
            .expect("compile");
        let xs = [1u32, 2, 3];
        for groups in [0u32, 65_536] {
            let err = program
                .run_async(&gpu, &[3, 0], &[&xs], 3, groups)
                .await
                .expect_err("groups out of range must be refused");
            assert!(err.contains("workgroups"), "{err}");
        }
    });
}
