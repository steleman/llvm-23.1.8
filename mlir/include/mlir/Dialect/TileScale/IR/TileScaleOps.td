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
      (`tilescale.quantize`, `tilescale.dequantize`).

    A format such as MXFP8, MXFP4 or NVFP4 is a choice of tile shape,
    element format, scale format and of the arithmetic that relates the
    scales; the dialect names none of them. The `mxfp` dialect, which does,
    can be decomposed into this one.

    Everything is a `memref` and nothing is hidden: the values of the tiles,
    the scales and the factors are ordinary matrices of `f32` or `i8` with
    one entry per tile, which ordinary operations can read and write. The
    arithmetic between the steps, such as the division that gives a global
    scale, is written with `arith`.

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
  let dependentDialects = ["::mlir::memref::MemRefDialect"];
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

class TileScale_Op<string mnemonic, list<Trait> traits = []> :
    Op<TileScale_Dialect, mnemonic, traits>;

def TileScale_Values : MemRefRankOf<[F32, BF16], [2]>;
def TileScale_Floats : MemRefRankOf<[F32], [2]>;
def TileScale_Bytes : MemRefRankOf<[I8], [2]>;
def TileScale_PerTile : MemRefRankOf<[F32, I8], [2]>;

def TileScale_AMaxOp : TileScale_Op<"amax"> {
  let summary = "Largest magnitude of each tile";
  let description = [{
    Writes, for each tile of the source, the largest absolute value of its
    elements, ignoring NaNs: 0 for a tile of NaNs only. The destination has
    one entry per tile.

    ```mlir
    // 128 rows of 4 blocks of 32.
    tilescale.amax %x into %amax tile [1, 32]
        : memref<128x128xf32>, memref<128x4xf32>
    // The whole matrix.
    tilescale.amax %x into %all tile [0, 0]
        : memref<128x128xf32>, memref<1x1xf32>
    ```
  }];
  let arguments = (ins TileScale_Values:$src, TileScale_Floats:$dst,
                       DenseI64ArrayAttr:$tile);
  let assemblyFormat = [{
    $src `into` $dst `tile` $tile attr-dict `:` type($src) `,` type($dst)
  }];
  let hasVerifier = 1;
}

def TileScale_BroadcastOp : TileScale_Op<"broadcast"> {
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
  }];
  let hasVerifier = 1;
}

def TileScale_EncodeScalesOp : TileScale_Op<"encode_scales"> {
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
  }];
  let hasVerifier = 1;
}

def TileScale_DecodeScalesOp : TileScale_Op<"decode_scales"> {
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
  }];
  let hasVerifier = 1;
}

def TileScale_QuantizeOp : TileScale_Op<"quantize"> {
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

    ```mlir
    tilescale.quantize %x, %enc into %data as e2m1 tile [1, 32]
        : memref<128x128xf32>, memref<128x4xf32>, memref<128x64xi8>
    ```
  }];
  let arguments = (ins TileScale_Values:$src, TileScale_Floats:$factors,
                       TileScale_Bytes:$data,
                       TileScale_ElementFormatAttr:$format,
                       DenseI64ArrayAttr:$tile, Optional<I64>:$seed);
  let assemblyFormat = [{
    $src `,` $factors `into` $data `as` $format `tile` $tile
    (`stochastic` `(` $seed^ `)`)? attr-dict
    `:` type($src) `,` type($factors) `,` type($data)
  }];
  let hasVerifier = 1;
}

def TileScale_DequantizeOp : TileScale_Op<"dequantize"> {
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
  }];
  let hasVerifier = 1;
}

#endif // MLIR_DIALECT_TILESCALE_IR_TILESCALEOPS_TD
