//===- TileScaleOps.td - TileScale dialect definition ------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_TILESCALE_IR_TILESCALEOPS_TD
#define MLIR_DIALECT_TILESCALE_IR_TILESCALEOPS_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Dialect
//===----------------------------------------------------------------------===//

def TileScale_Dialect : Dialect {
  let name = "tilescale";
  let cppNamespace = "::mlir::tilescale";
  let summary = "Tiles of a matrix, a scale for each, and scaled elements";
  let description = [{
    The `tilescale` dialect holds the steps that every block-scaled
    low-precision floating-point format is made of:

    * **tiling**: a matrix is taken as tiles of a fixed number of rows and
      columns, and one value is computed or held for each tile
      (`tilescale.amax`, `tilescale.broadcast`);
    * **scaling**: the value of a tile is turned into a scale in a scale
      format, and a scale into the factor that elements are multiplied by
      (`tilescale.encode_scales`, `tilescale.decode_scales`);
    * **encoding**: the elements of a tile, multiplied by its factor, are
      rounded to a small element format and stored, and the reverse
      (`tilescale.quantize`, `tilescale.dequantize`);
    * **multiplying**: matrices held this way are multiplied without being
      decoded to full precision first (`tilescale.matmul_transposed`), and
      matrices of plain `bf16` values by the same rule
      (`tilescale.values_matmul`).

    A format such as MXFP8, MXFP4 or NVFP4 is a choice of tile shape,
    element format, scale format and of the arithmetic that relates the
    scales; the dialect names none of them. The `mxfp` dialect, which does,
    can be decomposed into this one.

    Nothing is hidden: the values of the tiles, the scales and the factors
    are ordinary matrices of `f32` or `i8` with one entry per tile, which
    ordinary operations can read and write. The arithmetic between the
    steps, such as the division that gives a global scale, is written with
    `arith`.

    Every operation has two forms. On `memref`s it writes its destination
    and has no result. On tensors it is in destination-passing style, as
    the operations of `linalg` are: `into` names a tensor that gives the
    shape of the result, every element of which is written, and the
    operation returns the result. The operands of one operation are all
    `memref`s or all tensors.

    ```mlir
    tilescale.amax %x into %amax tile [1, 32]
        : memref<128x128xf32>, memref<128x4xf32>
    %t = tilescale.amax %xt into %init tile [1, 32]
        : tensor<128x128xf32>, tensor<128x4xf32> -> tensor<128x4xf32>
    ```

    Bufferization turns the second form into the first. On tensors of
    constants the operations fold: a matrix of constant weights is
    quantized when the program is compiled.

    A part of a constant matrix folds too. `--canonicalize` does not fold a
    `tensor.extract_slice` of a constant in general, since that can copy a
    large constant many times; the dialect adds the case in which every use
    of the slice, directly or through a reshape or a cast, is an operation
    of this dialect, which then folds in turn and leaves no copy. That is
    how a product of single rows of constant matrices is computed when the
    program is compiled.

    A tile is given as `tile [rows, cols]`. An extent of 0 stands for the
    whole dimension: `tile [1, 32]` is blocks of 32 along the rows,
    `tile [4, 32]` the same with scales shared by four rows, and
    `tile [0, 0]` the whole matrix. The last tile of a dimension is short if
    the extent is not a multiple.

    Element data is stored by rows, a row starting on a byte: one byte per
    element for the 8-bit formats, and two elements per byte for the 4-bit
    one, the first in the low four bits, with the unused half of the last
    byte of an odd row zero.

    The results are defined to the last bit and do not depend on the target.
  }];

  let useDefaultAttributePrinterParser = 1;
  let hasConstantMaterializer = 1;
  let dependentDialects = [
    "::mlir::arith::ArithDialect", "::mlir::memref::MemRefDialect"
  ];
}

//===----------------------------------------------------------------------===//
// Formats
//===----------------------------------------------------------------------===//

def TileScale_ElementFormat : I32EnumAttr<"ElementFormat", "element format", [
  I32EnumAttrCase<"E2M1", 0, "e2m1">,
  I32EnumAttrCase<"E4M3", 1, "e4m3">,
  I32EnumAttrCase<"E5M2", 2, "e5m2">
]> {
  let cppNamespace = "::mlir::tilescale";
  let genSpecializedAttr = 0;
}

def TileScale_ElementFormatAttr
    : EnumAttr<TileScale_Dialect, TileScale_ElementFormat, "element"> {
  let assemblyFormat = "$value";
}

def TileScale_ScaleFormat : I32EnumAttr<"ScaleFormat", "scale format", [
  I32EnumAttrCase<"E8M0", 0, "e8m0">,
  I32EnumAttrCase<"E4M3", 1, "e4m3">
]> {
  let cppNamespace = "::mlir::tilescale";
  let genSpecializedAttr = 0;
}

def TileScale_ScaleFormatAttr
    : EnumAttr<TileScale_Dialect, TileScale_ScaleFormat, "scale"> {
  let assemblyFormat = "$value";
}

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

/// An operation whose destination is its operand number `dst`.
class TileScale_Op<string mnemonic, int dst, list<Trait> traits = []> :
    Op<TileScale_Dialect, mnemonic,
       !listconcat(traits, [DestinationStyleOpInterface])> {
  let results = (outs Variadic<AnyRankedTensor>:$result);
  let hasFolder = 1;
  code extraDecls = "";
  let extraClassDeclaration = extraDecls # [{
    /// The destination: written in the memref form, the shape and the
    /// buffer of the result in the tensor form.
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      auto range = getODSOperandIndexAndLength(}] # dst # [{);
      return ::mlir::MutableOperandRange(getOperation(), range.first,
                                         range.second);
    }
    /// Whether this is the tensor form.
    bool hasTensorSemantics() { return getOperation()->getNumResults() != 0; }
  }];
}

class TileScale_Matrix<list<Type> elements>
    : AnyTypeOf<[MemRefRankOf<elements, [2]>, TensorRankOf<elements, [2]>]>;
def TileScale_Values : TileScale_Matrix<[F32, BF16]>;
def TileScale_Floats : TileScale_Matrix<[F32]>;
def TileScale_Bytes : TileScale_Matrix<[I8]>;
def TileScale_PerTile : TileScale_Matrix<[F32, I8]>;

def TileScale_AMaxOp : TileScale_Op<"amax", 1> {
  let summary = "Largest magnitude of each tile";
  let description = [{
    Writes, for each tile of the source, the largest absolute value of its
    elements, ignoring NaNs: 0 for a tile of NaNs only. The destination has
    one entry per tile.

    With `transposed` the matrix is the transpose of the source, which is
    read down its columns: the tiles are those of the transpose.

    ```mlir
    // 128 rows of 4 blocks of 32.
    tilescale.amax %x into %amax tile [1, 32]
        : memref<128x128xf32>, memref<128x4xf32>
    // The whole matrix.
    tilescale.amax %x into %all tile [0, 0]
        : memref<128x128xf32>, memref<1x1xf32>
    // The transpose of 4096 x 64: 64 rows of 128 blocks of 32.
    tilescale.amax %b transposed into %t tile [1, 32]
        : memref<4096x64xf32>, memref<64x128xf32>
    ```
  }];
  let arguments = (ins TileScale_Values:$src, TileScale_Floats:$dst,
                       DenseI64ArrayAttr:$tile, UnitAttr:$transposed);
  let assemblyFormat = [{
    $src (`transposed` $transposed^)? `into` $dst `tile` $tile attr-dict
    `:` type($src) `,` type($dst)
    (`->` type($result)^)?
  }];
  let hasVerifier = 1;
}

def TileScale_BroadcastOp : TileScale_Op<"broadcast", 1> {
  let summary = "Repeat the value of each tile over the tile";
  let description = [{
    Writes to each element of the destination the value of the tile that it
    is in: `dst[i][j] = src[i / rows][j / cols]`. With it a value per tile
    becomes a value per row, or per element.

    ```mlir
    // A scale for each block of four rows, repeated in each of the rows.
    tilescale.broadcast %tiles into %rows tile [4, 1]
        : memref<32x4xi8>, memref<128x4xi8>
    ```
  }];
  let arguments = (ins TileScale_PerTile:$src, TileScale_PerTile:$dst,
                       DenseI64ArrayAttr:$tile);
  let assemblyFormat = [{
    $src `into` $dst `tile` $tile attr-dict `:` type($src) `,` type($dst)
    (`->` type($result)^)?
  }];
  let hasVerifier = 1;
}

def TileScale_EncodeScalesOp : TileScale_Op<"encode_scales", 1> {
  let summary = "Encode a value per tile as a scale";
  let description = [{
    Encodes each value of the source, multiplied in `f32` by the optional
    `times` operand, in the scale format:

    * `e8m0`: a power of two, `2^(code - 127)`: the smallest one that is not
      below the value, limited to `2^-127` .. `2^127`. A NaN gives 255.
    * `e4m3`: the E4M3 value nearest to it, ties to even, the largest finite
      one if it is beyond that.

    ```mlir
    // The power of two that brings each block's largest magnitude within
    // the largest E2M1 value, 6.
    tilescale.encode_scales %amax into %scales as e8m0 times(%sixth)
        : memref<128x4xf32>, memref<128x4xi8>
    ```
  }];
  let arguments = (ins TileScale_Floats:$src, TileScale_Bytes:$dst,
                       TileScale_ScaleFormatAttr:$format,
                       Optional<F32>:$multiplier);
  let assemblyFormat = [{
    $src `into` $dst `as` $format (`times` `(` $multiplier^ `)`)? attr-dict
    `:` type($src) `,` type($dst)
    (`->` type($result)^)?
  }];
  let hasVerifier = 1;
}

def TileScale_DecodeScalesOp : TileScale_Op<"decode_scales", 1> {
  let summary = "The factor that each scale stands for";
  let description = [{
    Writes the value of each scale of the source, multiplied in `f32` by the
    optional `times` operand: the factor that decoding the elements of the
    tile multiplies by.

    With `reciprocal` it writes one divided by that, limited to the largest
    finite `f32`: the factor that encoding multiplies by.

    ```mlir
    tilescale.decode_scales %scales into %enc as e8m0 reciprocal
        : memref<128x4xi8>, memref<128x4xf32>
    tilescale.decode_scales %scales into %dec as e4m3 times(%global)
        : memref<128x8xi8>, memref<128x8xf32>
    ```
  }];
  let arguments = (ins TileScale_Bytes:$src, TileScale_Floats:$dst,
                       TileScale_ScaleFormatAttr:$format,
                       Optional<F32>:$multiplier, UnitAttr:$reciprocal);
  let assemblyFormat = [{
    $src `into` $dst `as` $format (`times` `(` $multiplier^ `)`)?
    (`reciprocal` $reciprocal^)? attr-dict `:` type($src) `,` type($dst)
    (`->` type($result)^)?
  }];
  let hasVerifier = 1;
}

def TileScale_QuantizeOp : TileScale_Op<"quantize", 2> {
  let summary = "Encode the elements of each tile against its factor";
  let description = [{
    Multiplies each element of the source in `f32` by the factor of its
    tile, rounds the product to the element format and stores it:

    | Format | Bits | Largest | NaN |
    |---|---|---|---|
    | `e2m1` | 4 | 6 | becomes +6 |
    | `e4m3` | 8 | 448 | kept, with its sign |
    | `e5m2` | 8 | 57344 | kept, with its sign |

    Rounding is to nearest, ties to even, and what is beyond the largest
    value becomes the largest value. With `stochastic(%seed)` a product
    between two values goes to the upper one with a probability equal to
    its position between them, in steps of 1/256: element `e`, counted by
    rows, uses byte `e mod 8`, the lowest first, of output `e / 8` of the
    splitmix64 generator started at the seed.

    `factors` has one entry per tile; `data` has the rows of the source and
    the bytes that a row takes.

    With `transposed` the matrix that is encoded is the transpose of the
    source, which is read down its columns: tiles, rows of `data` and the
    count of the elements for stochastic rounding are those of the
    transpose. Its blocks then run down the columns of the source, which is
    what the second operand of an ordinary product `a * b` needs.

    ```mlir
    tilescale.quantize %x, %enc into %data as e2m1 tile [1, 32]
        : memref<128x128xf32>, memref<128x4xf32>, memref<128x64xi8>
    ```
  }];
  let arguments = (ins TileScale_Values:$src, TileScale_Floats:$factors,
                       TileScale_Bytes:$data,
                       TileScale_ElementFormatAttr:$format,
                       DenseI64ArrayAttr:$tile, Optional<I64>:$seed,
                       UnitAttr:$transposed);
  let assemblyFormat = [{
    $src (`transposed` $transposed^)? `,` $factors `into` $data `as` $format
    `tile` $tile (`stochastic` `(` $seed^ `)`)? attr-dict
    `:` type($src) `,` type($factors) `,` type($data)
    (`->` type($result)^)?
  }];
  let hasVerifier = 1;
}

def TileScale_DequantizeOp : TileScale_Op<"dequantize", 2> {
  let summary = "Decode the elements of each tile with its factor";
  let description = [{
    Writes the value of each stored element multiplied in `f32` by the
    factor of its tile. A destination of `bf16` gets the product rounded to
    nearest, ties to even.

    ```mlir
    tilescale.dequantize %data, %dec into %x as e2m1 tile [1, 32]
        : memref<128x64xi8>, memref<128x4xf32>, memref<128x128xf32>
    ```
  }];
  let arguments = (ins TileScale_Bytes:$data, TileScale_Floats:$factors,
                       TileScale_Values:$dst,
                       TileScale_ElementFormatAttr:$format,
                       DenseI64ArrayAttr:$tile);
  let assemblyFormat = [{
    $data `,` $factors `into` $dst `as` $format `tile` $tile attr-dict
    `:` type($data) `,` type($factors) `,` type($dst)
    (`->` type($result)^)?
  }];
  let hasVerifier = 1;
}

def TileScale_MatmulTransposedOp : TileScale_Op<"matmul_transposed", 4> {
  let summary = "Product of two matrices of scaled elements";
  let description = [{
    `c = a * transpose(b)` for two matrices of stored elements with the
    factors of their tiles: `c[i][j]` is the dot product of row `i` of `a`
    and row `j` of `b`, both of `inner` elements, as `f32`.

    The elements of a row are taken in groups of `group`, the last one
    short if `inner` is not a multiple. For each group the products of the
    elements are summed; that sum is multiplied by the factor of the group
    in `a`, then by the one in `b`; and the results are added in the order
    of the groups. All of this is in `f64`, and the total is rounded to
    `f32` once.

    Within a group, element `k` (from 0) adds its product to partial sum
    `k mod 8`, and the eight are combined as
    `((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7))`. Products of E2M1 or
    E4M3 elements make sums of a group of up to 32 exact, whatever the
    order; with E5M2 the order matters and is this one. The result is thus
    defined to the last bit, and is what a vector unit with eight lanes of
    `f64` computes naturally.

    A group must not cross a tile of either operand: the number of columns
    of each tile is a multiple of `group`, or 0. The two element formats and
    the two tiles may differ.

    ```mlir
    // Two NVFP4-like matrices of 4096 columns: blocks of 16.
    tilescale.matmul_transposed %a, %fa, %b, %fb into %c inner(%n)
        as e2m1, e2m1 tile [1, 16], [1, 16] group(16)
        : memref<128x2048xi8>, memref<128x256xf32>,
          memref<64x2048xi8>, memref<64x256xf32>, memref<128x64xf32>
    ```
  }];
  let arguments = (ins TileScale_Bytes:$lhs, TileScale_Floats:$lhsFactors,
                       TileScale_Bytes:$rhs, TileScale_Floats:$rhsFactors,
                       TileScale_Floats:$dst, Index:$inner,
                       TileScale_ElementFormatAttr:$lhsFormat,
                       TileScale_ElementFormatAttr:$rhsFormat,
                       DenseI64ArrayAttr:$lhsTile,
                       DenseI64ArrayAttr:$rhsTile, I64Attr:$group);
  let assemblyFormat = [{
    $lhs `,` $lhsFactors `,` $rhs `,` $rhsFactors `into` $dst
    `inner` `(` $inner `)` `as` $lhsFormat `,` $rhsFormat
    `tile` $lhsTile `,` $rhsTile `group` `(` $group `)` attr-dict
    `:` type($lhs) `,` type($lhsFactors) `,` type($rhs) `,`
    type($rhsFactors) `,` type($dst)
    (`->` type($result)^)?
  }];
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def TileScale_ValuesMatmulOp : TileScale_Op<"values_matmul", 2> {
  let summary = "Product of two matrices of plain values, summed as tiles are";
  let description = [{
    The product of two matrices of `bf16` or `f32` values, as `f32`, summed
    exactly as `tilescale.matmul_transposed` sums: in groups of `group`
    elements with eight partial sums each, in `f64`, the groups added in
    order and the total rounded once. There are no tiles and no factors;
    each product of two values is exact in `f64`.

    * `c = a * b`, for `a` of `m x k` and `b` of `k x n`;
    * with `transposed`, `c = a * transpose(b)`, for `b` of `n x k`: both
      operands by rows, the dimension that is summed last.

    It is the product to use for operands that are kept in `bf16`, next to
    those that are kept in a block format: the two are then computed by
    the same rule, with the same result on every target.

    ```mlir
    tilescale.values_matmul %a, %b into %c group(32)
        : memref<128x4096xbf16>, memref<4096x64xbf16>, memref<128x64xf32>
    tilescale.values_matmul %a, %bt transposed into %c group(32)
        : memref<128x4096xbf16>, memref<64x4096xbf16>, memref<128x64xf32>
    ```
  }];
  let arguments = (ins TileScale_Values:$lhs, TileScale_Values:$rhs,
                       TileScale_Floats:$dst, I64Attr:$group,
                       UnitAttr:$transposed);
  let assemblyFormat = [{
    $lhs `,` $rhs (`transposed` $transposed^)? `into` $dst
    `group` `(` $group `)` attr-dict
    `:` type($lhs) `,` type($rhs) `,` type($dst)
    (`->` type($result)^)?
  }];
  let hasVerifier = 1;
}

def TileScale_ConvertOp : TileScale_Op<"convert", 1> {
  let summary = "Copy a matrix of values to the other value type";
  let description = [{
    Copies a matrix of `f32` or `bf16` values to a matrix of the same shape
    of either type. `bf16` to `f32` is exact; `f32` to `bf16` rounds to
    nearest, ties to even, and keeps a NaN a NaN. It is computed on the
    bits and does not depend on how a target converts to `bf16`.

    ```mlir
    tilescale.convert %c into %h : memref<128x64xf32>, memref<128x64xbf16>
    ```
  }];
  let arguments = (ins TileScale_Values:$src, TileScale_Values:$dst);
  let assemblyFormat = [{
    $src `into` $dst attr-dict `:` type($src) `,` type($dst)
    (`->` type($result)^)?
  }];
  let hasVerifier = 1;
}

#endif // MLIR_DIALECT_TILESCALE_IR_TILESCALEOPS_TD
