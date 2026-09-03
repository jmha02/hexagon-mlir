// RUN: linalg-hexagon-opt %s -hexkl-to-llvm | FileCheck %s

// HexKL runtime calls take the first logical element of each memref.  A
// batched attention slice can carry a dynamic descriptor offset, so lowering
// must not pass only the aligned allocation pointer.
func.func @hexkl_matmul_dynamic_offset(
    %lhs_base: memref<64x64xf16>, %rhs_base: memref<64x64xf16>,
    %out_base: memref<64x64xf32>, %row: index) {
  %lhs = memref.subview %lhs_base[%row, 0] [32, 64] [1, 1]
      : memref<64x64xf16> to memref<32x64xf16, strided<[64, 1], offset: ?>>
  %rhs = memref.subview %rhs_base[%row, 0] [32, 64] [1, 1]
      : memref<64x64xf16> to memref<32x64xf16, strided<[64, 1], offset: ?>>
  %out = memref.subview %out_base[%row, 0] [32, 64] [1, 1]
      : memref<64x64xf32> to memref<32x64xf32, strided<[64, 1], offset: ?>>
  hexkl.matmul ins(%lhs, %rhs : memref<32x64xf16, strided<[64, 1], offset: ?>>,
                   memref<32x64xf16, strided<[64, 1], offset: ?>>)
               outs(%out : memref<32x64xf32, strided<[64, 1], offset: ?>>)
  return
}

// CHECK-LABEL: func.func @hexkl_matmul_dynamic_offset
// CHECK: llvm.getelementptr
// CHECK: llvm.getelementptr
// CHECK: llvm.getelementptr
// CHECK: llvm.call @hexkl_matmul_f16f16_f32

func.func @hexkl_micro_copy_dynamic_offset(
    %hmx: memref<?xi8, 1>, %src_base: memref<64x64xf16>, %row: index) {
  %src = memref.subview %src_base[%row, 0] [32, 64] [1, 1]
      : memref<64x64xf16> to memref<32x64xf16, strided<[64, 1], offset: ?>>
  %zero = arith.constant 0 : i32
  %tile_row = arith.constant 0 : i32
  %tile_col = arith.constant 0 : i32
  %rows = arith.constant 32 : i32
  %cols = arith.constant 64 : i32
  hexkl.micro_hmx_copy_submatrix_to_f16(
      %hmx, %zero, %src, %tile_row, %tile_col, %rows, %cols)
      : memref<?xi8, 1>, i32, memref<32x64xf16, strided<[64, 1], offset: ?>>,
        i32, i32, i32, i32
  return
}

// CHECK-LABEL: func.func @hexkl_micro_copy_dynamic_offset
// CHECK: llvm.getelementptr
// CHECK: llvm.call @hexkl_micro_hmx_copy_submatrix_to_f16
