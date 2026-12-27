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
| `MXFP_FMT_FP8_B128_E4M3` | E4M3, 8 bits | 128 | E8M0 | no |
| `MXFP_FMT_FP8_B128_E5M2` | E5M2, 8 bits | 128 | E8M0 | no |

None of these formats has scalar values: an element means nothing without
the scale its block shares. The API therefore works on whole tensors, which
are three separate buffers: element data, one scale byte per block, and (for
some formats) one float for the tensor. See `include/mxfp/mxfp.h`.

The last two are the "FP8 block scaling" of NVIDIA Transformer Engine with
its default power-of-two scales, which is also what cuBLASLt takes for
128-element blocks. Transformer Engine keeps those scales as floats, and as
the factor that quantizing multiplies by; here they are E8M0 bytes of the
factor that decoding multiplies by, which is the reciprocal: rounding one down
to a power of two is rounding the other up, so the two agree.
`mxfp_e8m0_to_f32` converts.

Quantization can also share scales down the rows (`tile_rows` in
`mxfp_quantize_options`): the "2D" scaling used for weights, 16 x 16 for
NVFP4 and 128 x 128 for FP8 in blocks of 128. The stored form is the same,
with the scale repeated in each row.

bfloat16 is an ordinary scalar type, so besides the conversions there are
plain products of bfloat16 data: `mxfp_bf16_dot` and `mxfp_bf16_gemm_f32`
(`c = a * transpose(b)`, float result). Products of two bfloat16 values are
exact in a double, the sum is taken in double in a fixed order and rounded
to float once, and the vector kernels of the 8-bit formats do the work, so
the results are the same on every processor. The bfloat16 dot-product
instructions of AVX512-BF16, Armv8.6 and Zvfbfwma are not used: they
accumulate in float and differ from one another in rounding.

All the products here are `c = a * transpose(b)`: both operands given by
rows, with their blocks along the dimension that is summed, which is what
the hardware kernels take. For the ordinary `c = a * b`, quantize the second
operand with `mxfp_quantize_transposed_f32`, which makes its blocks run down
its columns; `mxfp_gemm_f32` with that operand then computes `a * b`.
bfloat16 has no blocks, and `mxfp_bf16_matmul_f32` is `a * b` directly.

## Layout

- 4-bit elements are packed two per byte: element `2i` in the low nibble of
  byte `i`, element `2i+1` in the high nibble.
- E2M1 codes: bit 3 sign, bits 2-1 exponent, bit 0 mantissa.
- Scales are a separate array, one byte per block, in row-major order.
- Blocks run along rows. Every row starts on a byte boundary and has its
  own blocks; a short final block is allowed.

## A register's worth of elements: `<mxfp/mxfp_vec.h>`

`mxfp_vec_t` holds as many elements as one vector register and is passed to
and returned from functions in one, for small kernels that work on a piece
of a row at a time. Its size follows the flags that the file is compiled
with:

| Target | Flags | Size |
|---|---|---|
| x86-64 | AVX-512 (F and BW) | 512 bits |
| x86-64 | AVX2 | 256 bits |
| x86-64 | neither | 128 bits (SSE2) |
| AArch64 | `-msve-vector-bits=<n>` | n bits (SVE) |
| AArch64 | otherwise, also SVE of unknown length | 128 bits (Advanced SIMD) |
| RISC-V | `-mrvv-vector-bits=<n>` or `=zvl` | n bits |
| RISC-V | otherwise | 128 bits, not in a vector register |

SVE and the V extension are scalable, so they only give a type of fixed size
when the length is on the command line. Advanced SIMD is part of every
AArch64 processor, which is why it is the fallback there, while RISC-V has
none.

Only the elements are in the register. The block scales are passed next to
them as a pointer and the global scale as a float: a structure that held a
vector and its scales would be passed through memory by every calling
convention involved. The header is `static inline` throughout, because the
size is part of the calling convention; translation units that exchange
these values must be compiled for the same size.

It offers load, store, decoding to floats and the dot product of two
registers, each giving the same bits as the library does for a row of that
many columns. There is no quantization of a single register: a global scale
belongs to the whole tensor.

## On a GPU: `libmxfp_cuda`

A separate, optional library runs the matrix product on an NVIDIA GPU with
the block-scaled tensor-core kernels of CUTLASS. `libmxfp` itself still
depends on nothing but the C library.

```sh
cmake -S libmxfp -B build -G Ninja -DLIBMXFP_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
ninja -C build check-mxfp-cuda        # needs the GPU
```

`<mxfp/mxfp_cuda.h>` has two ways to use it:

- `mxfp_cuda_gemm_f32()` takes the same operands as `mxfp_gemm_f32` in host
  memory, and copies them to the GPU and the result back.
- `mxfp_cuda_matrix_create()` copies a matrix to the GPU once,
  `mxfp_cuda_matrix_wrap()` adopts buffers that are on the GPU already, and
  `mxfp_cuda_gemm_f32_device()` multiplies two such matrices into device
  memory, with nothing copied to or from the host.

Loading the library is also enough to move code that a compiler generated
onto the GPU: it installs itself as the accelerator of `mxfp_rt_gemm_f32`,
the function that the MLIR `mxfp` dialect lowers `mxfp.matmul_transposed`
to. Products that it has a kernel for and that are large enough to be worth
the copies (4 * 2^20 element products or more) then run on the GPU, and
everything else on the processor as before. `mxfp_cuda_rt_enable(0)`
switches this off, and `MXFP_RT_VERBOSE` in the environment reports each
product that reaches the accelerator. `mxfp_gemm_f32` is never redirected.

The same mechanism serves matrices that a program keeps on the device:
`mxfp_rt_matrix_to_device()` returns a handle that is a copy on the GPU when
this library is loaded and a reference to the host buffers when it is not,
and `mxfp_rt_device_gemm_f32()` multiplies two handles where they are. The
MLIR type `!mxfp.device_matrix` lowers to these.

Results can stay there too. `mxfp_rt_device_gemm()` keeps the product on the
device, `mxfp_rt_values_quantize()` quantizes it there into the operand of
the next product, and `mxfp_rt_values_to_host()` fetches it
(`!mxfp.device_values` in MLIR). The quantization on the GPU,
`mxfp_cuda_quantize_f32_device()`, finds the largest magnitudes and encodes
the elements on the device, and has libmxfp compute the scales from those
magnitudes on the host (`mxfp_scales_from_amax()`), so that the result has
the bytes of `mxfp_quantize_f32`; `mxfp_cuda_matrix_download()` brings a
matrix back. It takes the options of `mxfp_quantize_f32`: stochastic
rounding gives the same bytes as on the processor, because the random bits
of an element depend only on the seed and the element's position and can be
computed for any element on its own; and scales shared down the rows
(`tile_rows`) cost nothing more, as the largest magnitudes pass through the
host anyway. It covers every format; the number of columns must be a
multiple of 32.

Both return `MXFP_ERR_UNSUPPORTED` when there is no suitable GPU or no
kernel for the operands, without computing anything, so that the caller can
use `mxfp_gemm_f32` instead.

- Kernels, for compute capability 12.x (`-arch=sm_120a`;
  `LIBMXFP_CUDA_ARCH` changes it): NVFP4 with NVFP4, MXFP4 with MXFP4, and
  MXFP8 with MXFP8 where each operand has E4M3 or E5M2 elements. The number
  of columns must be a multiple of 32.
- bfloat16 with bfloat16 (`mxfp_cuda_bf16_gemm_f32`) uses CUTLASS's general
  tensor-core kernel, since its Blackwell builders only cover the 8-, 6- and
  4-bit formats on this class of GPU; the number of columns must be a
  multiple of 8. bfloat16 matrices can also stay on the device
  (`mxfp_rt_bf16_to_device`, `mxfp_rt_device_bf16_gemm`), and a result that
  was kept there can be rounded to bfloat16 in place
  (`mxfp_rt_values_to_bf16`, with the bits of `mxfp_bf16_from_f32`), so a
  chain of bfloat16 products copies nothing between its steps.
- FP8 with one scale per tensor and FP8 in blocks of 128 use the MXFP8
  kernels: the first is MXFP8 with every block scale one and the tensor's
  scale applied to the whole product, the second MXFP8 with each scale
  repeated for the four blocks of 32 that it covers. As on the processor,
  the two operands must have the same blocks.
- CUTLASS 4.x must be among the CUDA toolkit's headers, or at
  `LIBMXFP_CUTLASS_INCLUDE_DIR`.
- The results agree with `mxfp_gemm_f32` to float rounding, not to the last
  bit.

On an RTX PRO 4500 Blackwell, a 2048 x 2048 product of rows of 4096 elements
took 7 to 10 ms through the host interface, nearly all of it copying, and
about 0.09 ms (4-bit formats) to 0.16 ms (8-bit) on the device, against 3 to
5 s for the AVX2 kernels on one loaded core of an i9-13900K.

## Compatibility with NVIDIA software

| Aspect | Status |
|---|---|
| Nibble order, E2M1/E4M3/E5M2 codes, saturation, NaN handling | Matches the software conversions in `cuda_fp4.hpp` / `cuda_fp8.hpp` (CUDA 13.2) |
| E8M0 scale (round up to a power of two) | Matches `cuda_fp8.hpp` |
| NVFP4 scales and element quantization | Follows appendix B of "Pretraining Large Language Models with NVFP4" and the order of float operations in Transformer Engine's `core_nvfp4.cuh` |
| MXFP8 quantization | Follows Transformer Engine's `quantize_mxfp8.cuh`; its `float_to_e8m0` was not available to check |
| Per-tensor FP8 | Scale = largest element value / tensor maximum; not checked against Transformer Engine |
| FP8 in blocks of 128, and scales shared down the rows | Follow the description in Transformer Engine's documentation, which was only available as a summary; not checked against its source |
| Stochastic rounding | Unbiased, but uses its own random generator: not bit-compatible |
| Scale layout that GPU matrix products require ("swizzled") | `mxfp_swizzle_scales` / `mxfp_unswizzle_scales`; follows the cuBLAS documentation ("1D Block Scaling Factors Layout") and the index functions in Transformer Engine's `cast/mxfp8/swizzle.cuh` and `cast/nvfp4/swizzle.cuh` |

The element encodings and the products of NVFP4 and of MXFP8 with E4M3 have
been compared with a GPU (an RTX PRO 4500 Blackwell): the conversions agree
exactly, and the products through cuBLASLt, from the same bytes and the
tiled scales, agree to float rounding. `test/gpu/README.md` has the method
and the results. What a GPU cannot settle is which scales quantization
chooses; that still rests on the paper and on Transformer Engine's source.

Products sum each block's element products first and multiply that sum by
the two block scales. Results can differ from a GPU in the last bits, since
the accumulation order there is not specified.

## Building and testing

```sh
cmake -S libmxfp -B build -G Ninja && ninja -C build check-mxfp
# or as an LLVM runtime
cmake -S runtimes -B build -G Ninja -DLLVM_ENABLE_RUNTIMES=libmxfp
```

When cross-compiling, `check-mxfp` runs the tests under
`CMAKE_CROSSCOMPILING_EMULATOR`. `mxfp-vec-test` covers `<mxfp/mxfp_vec.h>`
for the default flags. Of the other two, `mxfp-test` uses the public
interface, and `mxfp-kernel-test` compares the kernels of this
processor with the reference ones on their own outputs: the conversions over
random bit patterns and special values, and the raw block sums, which is
where a difference in the order of additions shows (the public results are
rounded to float, which hides nearly all of them).

## Kernels

`src/mxfp.c` is the portable reference implementation: integer and
float/double operations only, so that every target produces the same bytes.

The inner loops have vector implementations, chosen when the library is
first used:

| Name | Where | Used when |
|---|---|---|
| `avx2` | `src/kernels_x86.c` | the processor and system support AVX2 and FMA |
| `neon` | `src/kernels_aarch64.c` | always on AArch64 |
| `rvv` | `src/kernels_riscv.c` | Linux reports the V extension; any vector length |
| `reference` | `src/mxfp.c` | otherwise |

Two more sets exist for hardware that multiplies matrices. They are only
used when selected with `mxfp_select_kernel()`, because nothing measured
shows them to be faster (`mxfp_kernel_available()` lists what a processor
offers):

| Name | Where | What |
|---|---|---|
| `sme` | `src/kernels_aarch64.c` | Matrix products of 4-bit formats with the SME ZA array (outer products of signed bytes); tested under qemu at two vector lengths |
| `amx` | `src/kernels_x86.c` | The same with AMX tiles; compiled but never run, for want of a processor or an emulator with AMX |
| `reference-tiles` | `src/mxfp.c` | The portable code through the path those two take, so that it is tested everywhere |

They cover:

- quantization: the largest magnitude of each block, and encoding the
  elements, to nearest even or stochastically;
- dequantization;
- products of E2M1 x E2M1 (NVFP4, MXFP4) and of every pair of 8-bit element
  formats (MXFP8 and per-tensor FP8, E4M3 or E5M2, also mixed). A 4-bit
  operand with an 8-bit one uses the reference code.

The scale of each block is still computed one block at a time, and so are
bfloat16 conversions and the packing of 4-bit elements.

Everything assumes the default floating-point environment (rounding to
nearest).

Every kernel returns the same bits as the reference code, so results do not
depend on the processor:

- Encoding and decoding are defined bit for bit.
- E2M1 and E4M3 block sums are exact: a small integer for E2M1, at most 41
  significant bits for 32 E4M3 products.
- A block sum that involves E5M2 is not exact, so its order is fixed: eight
  partial sums, element `k` going to partial sum `k mod 8`, combined as
  `((s0+s4)+(s2+s6)) + ((s1+s5)+(s3+s7))`. Each product is exact, so fused
  multiply-add changes nothing.

A matrix product of 8-bit operands does not multiply the encoded bytes:
decoding an element costs more than multiplying it, and every row takes part
in many products. `mxfp_gemm_f32` decodes rows to doubles, a group of rows
and a range of columns at a time so that the decoded values stay in the
cache, and the kernels then only run fused multiply-adds. A single
`mxfp_dot` works on the encoded rows. Both give the same bits.

`mxfp_kernel_name()` reports the set in use and `mxfp_select_kernel()`
switches sets, which the tests use to compare them.
