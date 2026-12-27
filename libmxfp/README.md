# libmxfp

Quantization, dequantization and arithmetic for block-scaled low-precision
floating-point tensors, plus bfloat16 conversions. Plain C, depends on the C
library only, builds with Clang or GCC.

| Format | Elements | Block | Block scale | Global scale |
|---|---|---|---|---|
| `MXFP_FMT_MXFP8_E4M3` | E4M3, 8 bits | 32 | E8M0 (power of two) | no |
| `MXFP_FMT_MXFP8_E5M2` | E5M2, 8 bits | 32 | E8M0 | no |
| `MXFP_FMT_MXFP4` | E2M1, 4 bits | 32 | E8M0 | no |
| `MXFP_FMT_NVFP4` | E2M1, 4 bits | 16 | E4M3 | float |
| `MXFP_FMT_FP8_E4M3` | E4M3, 8 bits | none | none | float |
| `MXFP_FMT_FP8_E5M2` | E5M2, 8 bits | none | none | float |

None of these formats has scalar values: an element means nothing without
the scale its block shares. The API therefore works on whole tensors, which
are three separate buffers: element data, one scale byte per block, and (for
some formats) one float for the tensor. See `include/mxfp/mxfp.h`.

## Layout

- 4-bit elements are packed two per byte: element `2i` in the low nibble of
  byte `i`, element `2i+1` in the high nibble.
- E2M1 codes: bit 3 sign, bits 2-1 exponent, bit 0 mantissa.
- Scales are a separate array, one byte per block, in row-major order.
- Blocks run along rows. Every row starts on a byte boundary and has its
  own blocks; a short final block is allowed.

## Compatibility with NVIDIA software

| Aspect | Status |
|---|---|
| Nibble order, E2M1/E4M3/E5M2 codes, saturation, NaN handling | Matches the software conversions in `cuda_fp4.hpp` / `cuda_fp8.hpp` (CUDA 13.2) |
| E8M0 scale (round up to a power of two) | Matches `cuda_fp8.hpp` |
| NVFP4 scales and element quantization | Follows appendix B of "Pretraining Large Language Models with NVFP4" and the order of float operations in Transformer Engine's `core_nvfp4.cuh` |
| MXFP8 quantization | Follows Transformer Engine's `quantize_mxfp8.cuh`; its `float_to_e8m0` was not available to check |
| Per-tensor FP8 | Scale = largest element value / tensor maximum; not checked against Transformer Engine |
| Stochastic rounding | Unbiased, but uses its own random generator: not bit-compatible |
| Scale layout that GPU GEMM kernels require ("swizzled") | Not implemented yet |

Nothing here has been compared against the output of a GPU.

Products sum each block's element products first and multiply that sum by
the two block scales. Results can differ from a GPU in the last bits, since
the accumulation order there is not specified.

## Building and testing

```sh
cmake -S libmxfp -B build -G Ninja && ninja -C build check-mxfp
# or as an LLVM runtime
cmake -S runtimes -B build -G Ninja -DLLVM_ENABLE_RUNTIMES=libmxfp
```

When cross-compiling, `check-mxfp` runs the test under
`CMAKE_CROSSCOMPILING_EMULATOR`.

## Kernels

`src/mxfp.c` is the portable reference implementation: integer and
float/double operations only, so that every target produces the same bytes.

The products spend their time summing the element products of one block.
That step has vector implementations, chosen when the library is first used:

| Name | Where | Used when |
|---|---|---|
| `avx2` | `src/kernels_x86.c` | the processor and system support AVX2 and FMA |
| `neon` | `src/kernels_aarch64.c` | always on AArch64 |
| `rvv` | `src/kernels_riscv.c` | Linux reports the V extension; any vector length |
| `reference` | `src/mxfp.c` | otherwise |

They cover E2M1 x E2M1 (NVFP4, MXFP4) and E4M3 x E4M3 (MXFP8, per-tensor
FP8). Both block sums are exact - a small integer for E2M1, and at most 41
significant bits for 32 E4M3 products - so the vector kernels return the
same bits as the reference code and results do not depend on the processor.
Products involving E5M2, whose block sums are not exact, and mixed element
formats use the reference code. Quantization and dequantization are not
vectorized yet.

A matrix product of E4M3 operands does not multiply the encoded bytes:
decoding an element costs more than multiplying it, and every row takes part
in many products. `mxfp_gemm_f32` decodes rows to doubles, a group of rows
and a range of columns at a time so that the decoded values stay in the
cache, and the kernels then only run fused multiply-adds. A single
`mxfp_dot` still works on the encoded rows. Both give the same bits.

`mxfp_kernel_name()` reports the set in use and `mxfp_select_kernel()`
switches sets, which the tests use to compare them.
