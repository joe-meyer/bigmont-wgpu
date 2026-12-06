# Huge multiply: measured results (2026-12-05)

What was run, on what, and what it shows. Everything below was measured in this work, not estimated.

## Hardware and software

- GPU: AMD Radeon RX 6700 XT, driver 32.0.21045.16010 (as reported by Windows), Vulkan backend (`SHADER_INT64` available). Windows 11. wgpu pinned trunk `60cef2be`.
- CPU: AMD Ryzen 7 5800X, one thread (the CPU methods here are single-threaded).
- Second machine, for the NVIDIA runs and the CPU split run: NVIDIA GeForce RTX 4070 Laptop GPU, driver 615.71.09, Vulkan
  backend (`SHADER_INT64` available), Ubuntu 26.04; CPU AMD Ryzen 7 7840HS, one thread. The same wgpu pin. Its storage
  binding is 128 MiB too, so `max_product_limbs` is 2^25 there as well.
- Not run: any other GPU vendor (Intel, Apple), a software rasteriser, DX12 for the multiply itself (that
  backend of the same GPU has no `SHADER_INT64`; only the refusal path was run there), any browser (the huge multiply
  is native-only: it needs `SHADER_INT64`, which WebGPU does not offer).

## Correctness runs

- `cargo test -p megamath --lib arith::hugeint`: 13 passed. NTT, Karatsuba and the ladder against `num-bigint` at every size
  boundary (powers of two and their neighbours up to 2^10, 1 limb against many, unequal pairs, 5000-limb operands), with
  all-ones, lone-top-bit, alternating and random operands; `HugeInt` conversions, sign and two's complement.
- `cargo test -p megamath --test hugemul -- --test-threads=1`: 9 passed, 3 ignored (the manual runs below), on both GPUs. GPU against
  `num-bigint` at the same kinds of boundaries (convolution lengths around every power of two from 2^2 to 2^12), all-ones
  carry chains up to 100,000 limbs, 1e6 decimal digits (103,810 limbs) random and all-ones, GPU against the CPU transform
  at 65,536 limbs, the refusal of a product over the device's limit, the automatic CPU/GPU choice on both sides of every
  threshold, and the overloaded front door.
- Manual, `--ignored --release`: operands checked by residues modulo 2^64 - 1, 2^64 + 1, 2^61 - 1 and two other moduli
  (`num-bigint` is too slow at this size): random 1e8 decimal digits (10,381,026 limbs each) in 1.30 s; all-ones 1e8
  digits in 1.23 s (the longest carry chains); all-ones 2^24 limbs each in 1.33 s (the largest the binding admits; its
  coefficients reach 2^88 against a prime product of about 2^90.47). All passed. These times are wall time of
  `mul_limbs_async`: upload, three primes of transforms, reconstruction, carry resolve, readback.
- The same manual run on the RTX 4070 Laptop (Vulkan): random 1e8 digits in 0.54 s, all-ones 1e8 digits in 0.50 s, all-ones
  2^24 limbs each in 0.55 s. All passed.
- Manual, exact (no second implementation, no residues), on both GPUs, `the_largest_products_are_exact`: all-ones operands
  square to the closed form `(2^(32 n) - 1)^2 = 2^(64 n) - 2^(32 n + 1) + 1`, compared limb by limb, at n = 10,381,026
  (1e8 digits) and n = 2^24 (1.31 s and 1.33 s on the RX 6700 XT; 0.50 s and 0.55 s on the RTX 4070). And random
  operands satisfy `(a + b)^2 = a^2 + 2ab + b^2` limb for limb (four GPU multiplies each), at n = 10,381,026 and
  n = 2^24 - 2 (about 1.6e8 digits): 5.1 s and 4.2 s on the RX 6700 XT, 2.1 s and 2.2 s on the RTX 4070.
- Manual, CPU past one transform, `a_product_beyond_one_cpu_transform_is_split_and_checked` (RTX 4070 machine's CPU, one
  thread): operands of 2^25 + 1 limbs (about 3.2e8 digits each), one point over the largest transform, so `mul_limbs`
  splits the longer operand. All-ones: exact closed form, 107 s. Random: residues modulo the five moduli all agree, 124 s.
  The GPU was not run at this size (the product is over its limit); no CPU-against-GPU factor is claimed from it.
- A residue check is strong evidence, not a proof: a wrong product would have to agree with the right one modulo all five.

## Crossovers (`cargo run --release -p megamath --example hugemul_probe`, best of several runs)

Operands of the same length, in limbs. Times in ms.

| limbs each | schoolbook | Karatsuba (cut-off 64) | CPU transform | GPU transform |
|---|---|---|---|---|
| 128 | 0.011 | 0.008 | 0.023 | 2.15 |
| 1,024 | 0.657 | 0.266 | 0.679 | 2.37 |
| 4,096 | 11.24 | 2.39 | 3.21 | 2.57 |
| 8,192 | 44.5 | 7.20 | 6.92 | 2.82 |
| 65,536 | - | 203 | 67.8 | 2.59 |
| 1,048,576 | - | 17,185 | 1,352 | 26.4 |
| 4,194,304 | - | - | 6,156 | 178 |
| 10,381,026 (1e8 digits) | - | - | - | 1,280 |

- Karatsuba cut-off 64 beat 32 (by about 25%) and 128 at every size from 128 limbs up.
- The CPU transform first beats Karatsuba at 8,192 limbs; the GPU first beats the best CPU method at 8,192 limbs. The GPU has
  about 2 ms of fixed cost per call (buffers, bind groups, waits, readback), so below that size the CPU is faster.
- These became `Thresholds::default()` (`karatsuba` 64, `ntt` 8,192, `gpu` 8,192).
- The CPU numbers above 2^20 limbs for Karatsuba and the CPU transform above 2^22 were not measured (they take too long).
  No CPU time at 1e8 digits was measured, so no GPU-over-CPU factor is claimed there.

## Design notes that came out of the work

- A radix-2 transform in global memory (`n/2` butterflies per dispatch, no transpose, no bit reversal) is enough: the
  1e8-digit multiply takes about 1.3 s. A radix-4 or shared-memory variant would be faster; it was not tried.
- Workgroup shared memory is 16 KiB on the adapters measured, so a 2^25-point transform cannot be done in a few
  shared-memory passes; this is why the four-step decomposition of the design spec was not used.
- Limit: a product of `la + lb` limbs needs a buffer of that many words, and one storage binding is 128 MiB (2^25 words) on
  every adapter measured, so `la + lb <= 2^25`. The design spec's 2^25-limb operands would need a 2^26-point transform and
  sliced bindings; not built.
- Not built from the spec: a device Karatsuba, device-resident handles for chains of multiplies, `tune`-managed crossovers
  (the probe example records them instead), a `validate` self-test for the huge path, and fault-injection tests of the new
  runner.
