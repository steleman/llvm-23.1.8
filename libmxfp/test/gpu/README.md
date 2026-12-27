# libmxfp against an NVIDIA GPU

Two programs that compare the library with what a GPU computes. They are
not part of `check-mxfp`: they need the CUDA toolkit (with cuBLAS) and a GPU.

```sh
test/gpu/run-gpu-tests.sh <path to libmxfp.a> [<cuda root> [<arch>]]
```

| Program | What it compares |
|---|---|
| `gpu_conversions.cu` | Encoding to E2M1, E4M3 and E5M2 (round to nearest even, saturating), their decoding, the packing of two 4-bit elements in a byte, and the power-of-two (E8M0) scale, against the conversions of `<cuda_fp4.h>` and `<cuda_fp8.h>` run on the GPU, for about 4.5 million inputs: special values, the formats' ranges in fine steps, and random bit patterns |
| `gpu_products.cu` | `mxfp_gemm_f32` against the block-scaled matrix product of cuBLASLt, given the same quantized bytes and the scales from `mxfp_swizzle_scales()` |

A third program, `gpu_backend.cu`, tests `libmxfp_cuda` against
`mxfp_gemm_f32`; it is built and run by `check-mxfp-cuda` when the library
is configured with `-DLIBMXFP_ENABLE_CUDA=ON`.

The product test makes the scales differ by orders of magnitude from block
to block and from row to row, so that a scale in the wrong place is a gross
error. The results agree to rounding, not to the last bit: tensor cores do
not define the order of their additions.

How the buffers map to cuBLASLt, which is column-major: a matrix of R rows of
K elements is a K x R matrix whose columns are our rows; with A transposed
and B not, `D = transpose(A') * B'` is `c = a * transpose(b)`. The scales go
in with the rows as the outer dimension of the tiled layout, and the global
scales of NVFP4 as `alpha`.

## Results

On an NVIDIA RTX PRO 4500 Blackwell (compute capability 12.0), CUDA 13.2,
on 2026-12-27:

- Conversions: no difference in any of the comparisons. The header's
  software conversions on the host also agree with the GPU.
- Products, NVFP4 and MXFP8 with E4M3, for 128 x 128 x 128 up to
  300 x 130 x 4096, including sizes that leave the scale tiles partly
  filled: largest error 6.3e-07 of the sum of the magnitudes of the terms,
  which is float rounding. Between 1% and 60% of the results are identical
  to the last bit.
- The test fails, as it should, when the scales are given row-major, when
  the two dimensions of the tiling are swapped, when the global scales are
  left out, or when the two elements of a byte are swapped.

- `libmxfp_cuda` (CUTLASS 4.8.1): NVFP4, MXFP4, and MXFP8 with E4M3, with
  E5M2 and with one of each, from 1 x 1 x 64 to 2048 x 2048 x 4096, agree
  with `mxfp_gemm_f32` to 1.1e-06 of the sum of the magnitudes of the terms.
  The device interface gives the same bits as the host interface, also for
  wrapped buffers. The operands that it does not support are declined
  without touching the result.
- FP8 with one scale per tensor and FP8 in blocks of 128, which run on the
  MXFP8 kernels, agree with `mxfp_gemm_f32` in the same way (largest error
  1.4e-06), also with blocks of 128 that are short.
- Quantization on the device gives the bytes of `mxfp_quantize_f32` for
  all eight formats, on data with zeros,
  infinities, NaNs of both signs and a block of zeros: to nearest even, with
  stochastic rounding for two seeds, with scales shared down 16 rows, and
  with both.
- CUTLASS therefore covers what cuBLASLt refused on this GPU: MXFP4 and
  MXFP8 with E5M2. Those two were until then checked against the GPU only
  through their conversions.

Not covered, because cuBLASLt refuses them on this GPU: MXFP8 with E5M2,
MXFP4 (4-bit elements with power-of-two scales), and a 1 x 1 product. The
quantization recipes (which scales are chosen) are a matter of the software
that quantizes, not of the GPU, and are not checked here.
