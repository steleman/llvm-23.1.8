//===- MXFPOps.td - MXFP dialect definition ----------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_MXFP_IR_MXFPOPS_TD
#define MLIR_DIALECT_MXFP_IR_MXFPOPS_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Dialect
//===----------------------------------------------------------------------===//

def MXFP_Dialect : Dialect {
  let name = "mxfp";
  let cppNamespace = "::mlir::mxfp";
  let summary = "Block-scaled low-precision floating-point matrices";
  let description = [{
    The `mxfp` dialect models matrices held in the block-scaled
    floating-point formats used for neural-network weights, activations and
    gradients: MXFP8, MXFP4, NVFP4, and FP8 with a single scale per matrix
    or with a scale per block of 128 elements.

    None of these formats has scalar values. An element only has a meaning
    together with the scale factor that its block of 16 or 32 elements
    shares (128 for one of the FP8 forms), and NVFP4 adds one scale for the
    whole matrix. The dialect
    therefore has no element type. Its one type, `!mxfp.matrix`, stands for
    a whole quantized matrix: its element data, its block scales and its
    global scale. The operations quantize into that form, dequantize from
    it, and multiply matrices that are in it.

    The storage stays explicit. Element data and block scales live in two
    `memref`s of `i8` that the program allocates:

    * data: for each row, the elements in order; one byte each for the 8-bit
      formats and two per byte for the 4-bit ones, the first in the low
      four bits. A row takes `cols` bytes, or `ceil(cols / 2)`.
    * scales: for each row, one byte per block, `ceil(cols / block)` of
      them; unused by the formats without block scales.

    The conversions and the products also have a tensor form: the values
    are tensors, the element data and the scales are tensors of `i8` in one
    dimension, and an operation with a destination returns its result, as
    in destination-passing style. A matrix made from tensors holds their
    values. The tensor forms are not lowered to the runtime library: the
    `mxfp-decompose-to-tilescale` pass writes them in the `tilescale`
    dialect, where they fold on constants (a matrix of constant weights is
    quantized when the program is compiled) and are bufferized otherwise.
    Matrices that are kept on a device have no tensor form.

    Blocks run along the rows. This is the layout of the `libmxfp` runtime
    library, to which the `mxfp-lower-to-runtime-calls` pass lowers the
    operations, and of NVIDIA's software for these formats.
  }];

  let useDefaultTypePrinterParser = 1;
  let dependentDialects = ["::mlir::memref::MemRefDialect"];
}

//===----------------------------------------------------------------------===//
// Formats
//===----------------------------------------------------------------------===//

// The values are those of `mxfp_format` in <mxfp/mxfp.h>.
def MXFP_Format : I32EnumAttr<"Format", "block-scaled format", [
  I32EnumAttrCase<"MXFP8_E4M3", 0, "mxfp8_e4m3">,
  I32EnumAttrCase<"MXFP8_E5M2", 1, "mxfp8_e5m2">,
  I32EnumAttrCase<"MXFP4", 2, "mxfp4">,
  I32EnumAttrCase<"NVFP4", 3, "nvfp4">,
  I32EnumAttrCase<"FP8_E4M3", 4, "fp8_e4m3">,
  I32EnumAttrCase<"FP8_E5M2", 5, "fp8_e5m2">,
  I32EnumAttrCase<"FP8_B128_E4M3", 6, "fp8_b128_e4m3">,
  I32EnumAttrCase<"FP8_B128_E5M2", 7, "fp8_b128_e5m2">
]> {
  let cppNamespace = "::mlir::mxfp";
  let genSpecializedAttr = 0;
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

def MXFP_Matrix : TypeDef<MXFP_Dialect, "Matrix"> {
  let mnemonic = "matrix";
  let summary = "A matrix in a block-scaled format";
  let description = [{
    Syntax:

    ```
    matrix-type ::= `!mxfp.matrix` `<` format `,` dim `x` dim `>`
    format ::= `mxfp8_e4m3` | `mxfp8_e5m2` | `mxfp4` | `nvfp4`
             | `fp8_e4m3` | `fp8_e5m2` | `fp8_b128_e4m3` | `fp8_b128_e5m2`
    dim ::= integer-literal | `?`
    ```

    A quantized matrix of `rows x cols` elements: its element data, block
    scales and global scale. Blocks run along the rows.

    | Format | Elements | Block | Block scale | Global scale |
    |---|---|---|---|---|
    | `mxfp8_e4m3` | E4M3, 8 bits | 32 | E8M0 | no |
    | `mxfp8_e5m2` | E5M2, 8 bits | 32 | E8M0 | no |
    | `mxfp4` | E2M1, 4 bits | 32 | E8M0 | no |
    | `nvfp4` | E2M1, 4 bits | 16 | E4M3 | yes |
    | `fp8_e4m3` | E4M3, 8 bits | none | none | yes |
    | `fp8_e5m2` | E5M2, 8 bits | none | none | yes |
    | `fp8_b128_e4m3` | E4M3, 8 bits | 128 | E8M0 | no |
    | `fp8_b128_e5m2` | E5M2, 8 bits | 128 | E8M0 | no |

    Example: `!mxfp.matrix<nvfp4, 128x?>`
  }];
  let parameters = (ins
    "::mlir::mxfp::Format":$format,
    ArrayRefParameter<"int64_t">:$shape
  );
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    int64_t getRows() const { return getShape()[0]; }
    int64_t getCols() const { return getShape()[1]; }
    unsigned getNumDynamicDims() const {
      return ShapedType::isDynamic(getRows()) + ShapedType::isDynamic(getCols());
    }
    /// Elements that share a block scale; 0 if the format has none.
    unsigned getBlockSize() const;
    /// Bits of an element: 4 or 8.
    unsigned getElementBits() const;
    /// Whether the format uses the global scale.
    bool hasGlobalScale() const;
    /// Bytes of element data and number of block scales of one row, or
    /// ShapedType::kDynamic if the number of columns is dynamic.
    int64_t getRowDataBytes() const;
    int64_t getRowScales() const;
  }];
}

def MXFP_DeviceMatrix : TypeDef<MXFP_Dialect, "DeviceMatrix"> {
  let mnemonic = "device_matrix";
  let summary = "A matrix in a block-scaled format that stays on a device";
  let description = [{
    Syntax:

    ```
    device-matrix-type ::= `!mxfp.device_matrix` `<` format `,` dim `x` dim `>`
    ```

    A matrix that the runtime keeps where products are computed, which is a
    GPU if the program runs with one and its own memory otherwise, so that
    it can take part in many products without being copied each time. It is
    made from an `!mxfp.matrix` of the same format and shape by
    `mxfp.to_device` and given up by `mxfp.release`.

    Example: `!mxfp.device_matrix<nvfp4, 4096x4096>`
  }];
  let parameters = (ins
    "::mlir::mxfp::Format":$format,
    ArrayRefParameter<"int64_t">:$shape
  );
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    /// The type of the matrix as it is in host memory.
    MatrixType getHostType() const {
      return MatrixType::get(getContext(), getFormat(), getShape());
    }
  }];
}

def MXFP_DeviceValues : TypeDef<MXFP_Dialect, "DeviceValues"> {
  let mnemonic = "device_values";
  let summary = "A matrix of floats that stays on a device";
  let description = [{
    Syntax:

    ```
    device-values-type ::= `!mxfp.device_values` `<` dim `x` dim `>`
    ```

    The result of a product, as `f32` values, left where it was computed:
    on a GPU if the program runs with one, in the runtime's memory
    otherwise. It can be quantized there into an operand of the next
    product (`mxfp.device_quantize`), copied to a `memref`
    (`mxfp.from_device`), and must be given up with `mxfp.release`.

    Example: `!mxfp.device_values<128x4096>`
  }];
  let parameters = (ins ArrayRefParameter<"int64_t">:$shape);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    int64_t getRows() const { return getShape()[0]; }
    int64_t getCols() const { return getShape()[1]; }
  }];
}

def MXFP_DeviceBF16 : TypeDef<MXFP_Dialect, "DeviceBF16"> {
  let mnemonic = "device_bf16";
  let summary = "A matrix of bfloat16 that stays on a device";
  let description = [{
    Syntax:

    ```
    device-bf16-type ::= `!mxfp.device_bf16` `<` dim `x` dim `>`
    ```

    A matrix of `bf16` values kept for products: on a GPU if the program
    runs with one, in host memory otherwise. `mxfp.bf16_to_device` makes one
    from a `memref`, `mxfp.device_to_bf16` from the result of a product, and
    it must be given up with `mxfp.release`.

    Example: `!mxfp.device_bf16<128x4096>`
  }];
  let parameters = (ins ArrayRefParameter<"int64_t">:$shape);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    int64_t getRows() const { return getShape()[0]; }
    int64_t getCols() const { return getShape()[1]; }
  }];
}

def MXFP_AnyDevice
    : AnyTypeOf<[MXFP_DeviceMatrix, MXFP_DeviceValues, MXFP_DeviceBF16]>;

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

class MXFP_Op<string mnemonic, list<Trait> traits = []> :
    Op<MXFP_Dialect, mnemonic, traits>;

// Operands that can be memrefs or, for the tensor forms, tensors.
class MXFP_Shaped<list<Type> elements, int rank>
    : AnyTypeOf<[MemRefRankOf<elements, [rank]>,
                 TensorRankOf<elements, [rank]>]>;
def MXFP_Bytes : MXFP_Shaped<[I8], 1>;
def MXFP_Values : MXFP_Shaped<[F32, BF16], 2>;
def MXFP_Floats : MXFP_Shaped<[F32], 2>;

def MXFP_PackOp : MXFP_Op<"pack", [Pure]> {
  let summary = "Form a matrix from its buffers";
  let description = [{
    Makes a matrix out of element data and block scales that are already in
    the format, for example data that was read from a file or produced on a
    GPU, and of the global scale. A size in brackets is given for each
    dynamic dimension of the result type. The matrix refers to the buffers:
    nothing is copied.

    The global scale is the factor that decoding multiplies by; formats
    without one ignore it. Formats without block scales ignore `scales`.

    ```mlir
    %m = mxfp.pack %data, %scales, %global [%rows]
        : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, ?x4096>
    ```
  }];
  let arguments = (ins MXFP_Bytes:$data, MXFP_Bytes:$scales, F32:$global,
                       Variadic<Index>:$dynamicSizes);
  let results = (outs MXFP_Matrix:$result);
  let assemblyFormat = [{
    $data `,` $scales `,` $global (`[` $dynamicSizes^ `]`)? attr-dict
    `:` type($data) `,` type($scales) `to` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def MXFP_QuantizeOp : MXFP_Op<"quantize"> {
  let summary = "Quantize a matrix of floats";
  let description = [{
    Quantizes the `f32` or `bf16` values of `src` into the format of the
    result type, writing the element data and the block scales to the two
    `i8` buffers. The result is the matrix that those buffers and the global
    scale that the operation computes make up.

    Elements are rounded to nearest, ties to even, and saturate. With
    `stochastic(%seed)` they are rounded up or down at random instead, with
    the probability of rounding up equal to the fraction that is rounded
    away, which makes the result unbiased; the `i64` seed selects the
    sequence of random numbers.

    With `tile_rows(n)` the blocks share their scale down the rows as well,
    in groups of `n` rows: the "2D" scaling used for weights, with 16 for
    `nvfp4`, which gives the same scales for a matrix and its transpose.
    The matrix is stored as usual, with the scale repeated in each row.

    With `transposed` the result is the transpose of the source, a matrix of
    as many rows as the source has columns, with its blocks running down
    the columns of the source. That is the second operand that the ordinary
    product `a * b` needs: `mxfp.matmul_transposed` of `a` and of `b`
    quantized this way computes `a * b`.

    ```mlir
    %m = mxfp.quantize %src into %data, %scales
        : memref<128x4096xf32>, memref<?xi8>, memref<?xi8>
          to !mxfp.matrix<nvfp4, 128x4096>
    %g = mxfp.quantize %grad into %data, %scales stochastic(%seed) : ...
    %w = mxfp.quantize %weights into %data, %scales tile_rows(16) : ...
    %b = mxfp.quantize %kxn into %data, %scales transposed
        : memref<4096x64xf32>, memref<?xi8>, memref<?xi8>
          to !mxfp.matrix<nvfp4, 64x4096>
    ```
  }];
  let arguments = (ins MXFP_Values:$src, MXFP_Bytes:$data, MXFP_Bytes:$scales,
                       Optional<I64>:$seed,
                       OptionalAttr<I64Attr>:$tileRows,
                       UnitAttr:$transposed);
  let results = (outs MXFP_Matrix:$result);
  let assemblyFormat = [{
    $src `into` $data `,` $scales (`stochastic` `(` $seed^ `)`)?
    (`tile_rows` `(` $tileRows^ `)`)? (`transposed` $transposed^)? attr-dict
    `:` type($src) `,` type($data) `,` type($scales) `to` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def MXFP_DequantizeOp : MXFP_Op<"dequantize"> {
  let summary = "Decode a matrix to floats";
  let description = [{
    Writes the values of the matrix to `dst` as `f32` or `bf16`.

    ```mlir
    mxfp.dequantize %m into %dst
        : !mxfp.matrix<nvfp4, 128x4096>, memref<128x4096xf32>
    ```
  }];
  let arguments = (ins MXFP_Matrix:$matrix, MXFP_Values:$dst);
  let results = (outs Variadic<AnyRankedTensor>:$result);
  let assemblyFormat = [{
    $matrix `into` $dst attr-dict `:` qualified(type($matrix)) `,` type($dst)
    (`->` type($result)^)?
  }];
  let hasVerifier = 1;
}

def MXFP_GlobalScaleOp : MXFP_Op<"global_scale", [Pure]> {
  let summary = "The global scale of a matrix";
  let description = [{
    The factor that decoding the matrix multiplies by, which is what
    `mxfp.pack` takes; 1 for a format without a global scale that came from
    `mxfp.quantize`.

    ```mlir
    %s = mxfp.global_scale %m : !mxfp.matrix<nvfp4, 128x4096>
    ```
  }];
  let arguments = (ins MXFP_Matrix:$matrix);
  let results = (outs F32:$result);
  let assemblyFormat = "$matrix attr-dict `:` qualified(type($matrix))";
}

def MXFP_DataOp : MXFP_Op<"data", [Pure]> {
  let summary = "The element data of a matrix made from tensors";
  let description = [{
    The element data of a matrix as a tensor of `i8` in one dimension: for
    each row the bytes that the row takes, as the dialect lays them out. It
    is for matrices in the tensor form, whose bytes are values of the
    matrix; the bytes of a matrix on `memref`s are in the buffer that the
    program gave.

    `mxfp-decompose-to-tilescale` replaces the operation by the tensor
    that the matrix was made from, which has to be at hand: the matrix is
    the result of an `mxfp.quantize` or an `mxfp.pack` on tensors in the
    same function.

    ```mlir
    %bytes = mxfp.data %m : !mxfp.matrix<nvfp4, 128x4096> -> tensor<262144xi8>
    ```
  }];
  let arguments = (ins MXFP_Matrix:$matrix);
  let results = (outs TensorRankOf<[I8], [1]>:$result);
  let assemblyFormat = [{
    $matrix attr-dict `:` qualified(type($matrix)) `->` type($result)
  }];
  let hasVerifier = 1;
}

def MXFP_ScalesOp : MXFP_Op<"scales", [Pure]> {
  let summary = "The block scales of a matrix made from tensors";
  let description = [{
    The block scales of a matrix as a tensor of `i8` in one dimension, one
    byte per block for each row; empty for a format without block scales.
    As `mxfp.data`, it is for matrices in the tensor form.

    ```mlir
    %s = mxfp.scales %m : !mxfp.matrix<nvfp4, 128x4096> -> tensor<32768xi8>
    ```
  }];
  let arguments = (ins MXFP_Matrix:$matrix);
  let results = (outs TensorRankOf<[I8], [1]>:$result);
  let assemblyFormat = [{
    $matrix attr-dict `:` qualified(type($matrix)) `->` type($result)
  }];
  let hasVerifier = 1;
}

def MXFP_MatmulTransposedOp : MXFP_Op<"matmul_transposed"> {
  let summary = "Product of a matrix and the transpose of another";
  let description = [{
    `c = a * transpose(b)`: `c[i][j]` is the dot product of row `i` of `a`
    and row `j` of `b`, written to a `memref` of `f32` with as many rows as
    `a` and as many columns as `b` has rows. Both operands have their blocks
    along the dimension that the product sums over, which is the form that
    hardware for these formats takes. They must have the same number of
    columns and the same block size; their element formats may differ.

    The products of each block are summed, that sum is multiplied by the two
    block scales, and the results are added in block order. That is exact to
    the last bit on a processor. The runtime may compute the product on a
    GPU instead, where the order of the additions is not defined and the
    result agrees to rounding only.

    ```mlir
    mxfp.matmul_transposed %a, %b into %c
        : !mxfp.matrix<nvfp4, 128x4096>, !mxfp.matrix<nvfp4, 64x4096>,
          memref<128x64xf32>
    ```
  }];
  let arguments = (ins MXFP_Matrix:$lhs, MXFP_Matrix:$rhs,
                       MXFP_Floats:$dst);
  let results = (outs Variadic<AnyRankedTensor>:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs `into` $dst attr-dict
    `:` qualified(type($lhs)) `,` qualified(type($rhs)) `,` type($dst)
    (`->` type($result)^)?
  }];
  let hasVerifier = 1;
}

def MXFP_ToDeviceOp : MXFP_Op<"to_device"> {
  let summary = "Keep a matrix where products are computed";
  let description = [{
    Gives the matrix to the runtime to keep for products. With a GPU, the
    element data and the scales are copied to it once, here; without one,
    the result refers to the buffers of the matrix. In both cases those
    buffers must stay valid and unchanged until the result is released with
    `mxfp.release`.

    ```mlir
    %w = mxfp.to_device %m
        : !mxfp.matrix<nvfp4, 4096x4096> to !mxfp.device_matrix<nvfp4, 4096x4096>
    ```
  }];
  let arguments = (ins MXFP_Matrix:$matrix);
  let results = (outs MXFP_DeviceMatrix:$result);
  let assemblyFormat = [{
    $matrix attr-dict `:` qualified(type($matrix)) `to`
    qualified(type($result))
  }];
  let hasVerifier = 1;
}

def MXFP_ReleaseOp : MXFP_Op<"release"> {
  let summary = "Give up a matrix that was kept for products";
  let description = [{
    Frees a matrix or a result that is kept on a device: what
    `mxfp.to_device`, `mxfp.device_quantize` or
    `mxfp.device_matmul_transposed_keep` made. The value must not be used
    afterwards.

    ```mlir
    mxfp.release %w : !mxfp.device_matrix<nvfp4, 4096x4096>
    mxfp.release %r : !mxfp.device_values<128x4096>
    mxfp.release %h : !mxfp.device_bf16<128x4096>
    ```
  }];
  let arguments = (ins MXFP_AnyDevice:$matrix);
  let assemblyFormat = "$matrix attr-dict `:` qualified(type($matrix))";
}

def MXFP_DeviceMatmulTransposedOp : MXFP_Op<"device_matmul_transposed"> {
  let summary = "Product of two matrices that are kept for products";
  let description = [{
    `c = a * transpose(b)` as `mxfp.matmul_transposed` computes it, for two
    matrices that `mxfp.to_device` made. On a GPU the operands are there
    already and only the result is copied, to a `memref` of `f32` in host
    memory. The result agrees with `mxfp.matmul_transposed` to rounding on a
    GPU and to the last bit otherwise.

    ```mlir
    mxfp.device_matmul_transposed %x, %w into %c
        : !mxfp.device_matrix<nvfp4, 128x4096>,
          !mxfp.device_matrix<nvfp4, 4096x4096>, memref<128x4096xf32>
    ```
  }];
  let arguments = (ins MXFP_DeviceMatrix:$lhs, MXFP_DeviceMatrix:$rhs,
                       MemRefRankOf<[F32], [2]>:$dst);
  let assemblyFormat = [{
    $lhs `,` $rhs `into` $dst attr-dict
    `:` qualified(type($lhs)) `,` qualified(type($rhs)) `,` type($dst)
  }];
  let hasVerifier = 1;
}

def MXFP_DeviceMatmulTransposedKeepOp
    : MXFP_Op<"device_matmul_transposed_keep"> {
  let summary = "Product of two kept matrices, with the result kept as well";
  let description = [{
    `c = a * transpose(b)` as `mxfp.device_matmul_transposed` computes it,
    with the result left where it was computed instead of copied to host
    memory: rows of the first operand by rows of the second.

    ```mlir
    %r = mxfp.device_matmul_transposed_keep %x, %w
        : !mxfp.device_matrix<nvfp4, 128x4096>,
          !mxfp.device_matrix<nvfp4, 4096x4096>
          to !mxfp.device_values<128x4096>
    ```
  }];
  let arguments = (ins MXFP_DeviceMatrix:$lhs, MXFP_DeviceMatrix:$rhs);
  let results = (outs MXFP_DeviceValues:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` qualified(type($lhs)) `,`
    qualified(type($rhs)) `to` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def MXFP_DeviceQuantizeOp : MXFP_Op<"device_quantize"> {
  let summary = "Quantize a kept result into a kept matrix";
  let description = [{
    Quantizes a result that is kept on a device to the format of the result
    type into a matrix that is kept there as well, to nearest even or with
    `stochastic(%seed)`, and with `tile_rows(n)`, as `mxfp.quantize` does: the
    result of one product becomes an operand of the next without being
    copied to host memory and back. The matrix has the element data and the
    scales that `mxfp.quantize` gives for the same values. Blocks run along
    the rows of the result.

    Both the operand and the result still have to be released.

    ```mlir
    %h = mxfp.device_quantize %r
        : !mxfp.device_values<128x4096> to !mxfp.device_matrix<nvfp4, 128x4096>
    ```
  }];
  let arguments = (ins MXFP_DeviceValues:$values, Optional<I64>:$seed,
                       OptionalAttr<I64Attr>:$tileRows);
  let results = (outs MXFP_DeviceMatrix:$result);
  let assemblyFormat = [{
    $values (`stochastic` `(` $seed^ `)`)? (`tile_rows` `(` $tileRows^ `)`)?
    attr-dict `:` qualified(type($values)) `to`
    qualified(type($result))
  }];
  let hasVerifier = 1;
}

def MXFP_FromDeviceOp : MXFP_Op<"from_device"> {
  let summary = "Copy a kept result to host memory";
  let description = [{
    Copies the values of a result that is kept on a device to a `memref` of
    `f32`.

    ```mlir
    mxfp.from_device %r into %c
        : !mxfp.device_values<128x4096>, memref<128x4096xf32>
    ```
  }];
  let arguments = (ins MXFP_DeviceValues:$values,
                       MemRefRankOf<[F32], [2]>:$dst);
  let assemblyFormat = [{
    $values `into` $dst attr-dict `:` qualified(type($values)) `,` type($dst)
  }];
  let hasVerifier = 1;
}

def MXFP_BF16Values : MXFP_Shaped<[BF16], 2>;

def MXFP_BF16MatmulTransposedOp : MXFP_Op<"bf16_matmul_transposed"> {
  let summary = "Product of a bfloat16 matrix and the transpose of another";
  let description = [{
    `c = a * transpose(b)` for two matrices of `bf16`, written to a `memref`
    of `f32`: `c[i][j]` is the dot product of row `i` of `a` and row `j` of
    `b`. bfloat16 is an ordinary element type with no scales, so the
    operands are plain `memref`s.

    Each product of two elements is exact, and the sum is rounded to `f32`
    once; on a processor the result is the same on every target. The runtime
    may compute a large product on a GPU instead, where the sum is taken in
    `f32` and the result agrees to rounding.

    ```mlir
    mxfp.bf16_matmul_transposed %a, %b into %c
        : memref<128x4096xbf16>, memref<64x4096xbf16>, memref<128x64xf32>
    ```
  }];
  let arguments = (ins MXFP_BF16Values:$lhs, MXFP_BF16Values:$rhs,
                       MXFP_Floats:$dst);
  let results = (outs Variadic<AnyRankedTensor>:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs `into` $dst attr-dict
    `:` type($lhs) `,` type($rhs) `,` type($dst)
    (`->` type($result)^)?
  }];
  let hasVerifier = 1;
}

def MXFP_BF16MatmulOp : MXFP_Op<"bf16_matmul"> {
  let summary = "Product of two bfloat16 matrices";
  let description = [{
    The ordinary product `c = a * b` of two matrices of `bf16`, `a` of
    `m x k` and `b` of `k x n`, written to a `memref` of `m x n` `f32`. It is
    `mxfp.bf16_matmul_transposed` applied to the transpose of `b`, which the
    runtime forms.

    ```mlir
    mxfp.bf16_matmul %a, %b into %c
        : memref<128x4096xbf16>, memref<4096x64xbf16>, memref<128x64xf32>
    ```
  }];
  let arguments = (ins MXFP_BF16Values:$lhs, MXFP_BF16Values:$rhs,
                       MXFP_Floats:$dst);
  let results = (outs Variadic<AnyRankedTensor>:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs `into` $dst attr-dict
    `:` type($lhs) `,` type($rhs) `,` type($dst)
    (`->` type($result)^)?
  }];
  let hasVerifier = 1;
}

def MXFP_BF16ToDeviceOp : MXFP_Op<"bf16_to_device"> {
  let summary = "Keep a bfloat16 matrix for products";
  let description = [{
    Makes a matrix of `bf16` that stays where products are computed: with a
    GPU the values are copied to it once, here. Without one the result
    refers to the `memref`. Either way the `memref` must stay valid and
    unchanged until the result is released with `mxfp.release`.

    ```mlir
    %w = mxfp.bf16_to_device %weights
        : memref<4096x4096xbf16> to !mxfp.device_bf16<4096x4096>
    ```
  }];
  let arguments = (ins MemRefRankOf<[BF16], [2]>:$src);
  let results = (outs MXFP_DeviceBF16:$result);
  let assemblyFormat = [{
    $src attr-dict `:` type($src) `to` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def MXFP_DeviceBF16MatmulTransposedKeepOp
    : MXFP_Op<"device_bf16_matmul_transposed_keep"> {
  let summary = "Product of two kept bfloat16 matrices, kept as well";
  let description = [{
    `c = a * transpose(b)` as `mxfp.bf16_matmul_transposed` computes it, for
    two matrices that are kept for products, with the result left where it
    was computed: rows of the first operand by rows of the second, as
    `f32`. On a GPU nothing is copied. `mxfp.from_device` copies the result
    to a `memref`, `mxfp.device_to_bf16` and `mxfp.device_quantize` make it
    the operand of a next product.

    ```mlir
    %r = mxfp.device_bf16_matmul_transposed_keep %x, %w
        : !mxfp.device_bf16<128x4096>, !mxfp.device_bf16<4096x4096>
          to !mxfp.device_values<128x4096>
    ```
  }];
  let arguments = (ins MXFP_DeviceBF16:$lhs, MXFP_DeviceBF16:$rhs);
  let results = (outs MXFP_DeviceValues:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` qualified(type($lhs)) `,`
    qualified(type($rhs)) `to` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def MXFP_DeviceToBF16Op : MXFP_Op<"device_to_bf16"> {
  let summary = "Round a kept result to a kept bfloat16 matrix";
  let description = [{
    Rounds a result that is kept on a device to `bf16`, to nearest even,
    where it is: the values are those of `arith.truncf` from `f32`. Both
    the operand and the result still have to be released.

    ```mlir
    %h = mxfp.device_to_bf16 %r
        : !mxfp.device_values<128x4096> to !mxfp.device_bf16<128x4096>
    ```
  }];
  let arguments = (ins MXFP_DeviceValues:$values);
  let results = (outs MXFP_DeviceBF16:$result);
  let assemblyFormat = [{
    $values attr-dict `:` qualified(type($values)) `to`
    qualified(type($result))
  }];
  let hasVerifier = 1;
}

def MXFP_DotOp : MXFP_Op<"dot"> {
  let summary = "Dot product of two rows";
  let description = [{
    The dot product of a row of one matrix and a row of another, computed as
    `mxfp.matmul_transposed` computes each of its elements.

    ```mlir
    %d = mxfp.dot %a[%i], %b[%j]
        : !mxfp.matrix<nvfp4, 128x4096>, !mxfp.matrix<nvfp4, 64x4096>
    ```
  }];
  let arguments = (ins MXFP_Matrix:$lhs, Index:$lhsRow, MXFP_Matrix:$rhs,
                       Index:$rhsRow);
  let results = (outs F32:$result);
  let assemblyFormat = [{
    $lhs `[` $lhsRow `]` `,` $rhs `[` $rhsRow `]` attr-dict
    `:` qualified(type($lhs)) `,` qualified(type($rhs))
  }];
  let hasVerifier = 1;
}

#endif // MLIR_DIALECT_MXFP_IR_MXFPOPS_TD
