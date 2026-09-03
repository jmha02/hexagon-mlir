// RUN: linalg-hexagon-opt %s -batch-matmul-to-hexkl | FileCheck %s

// A default-layout attention GEMM has runtime operands, so it cannot use the
// HexKL macro API. This pass exposes one rank-2 matmul per batch for the
// HexKL micro path.
func.func @attention_batch(
    %lhs: tensor<2x32x64xf16>, %rhs: tensor<2x64x32xf16>,
    %init: tensor<2x32x32xf32>) -> tensor<2x32x32xf32> {
  %result = linalg.batch_matmul
      ins(%lhs, %rhs : tensor<2x32x64xf16>, tensor<2x64x32xf16>)
      outs(%init : tensor<2x32x32xf32>) -> tensor<2x32x32xf32>
  return %result : tensor<2x32x32xf32>
}

// CHECK-LABEL: func.func @attention_batch
// CHECK: scf.for
// CHECK: tensor.extract_slice
// CHECK: tensor.extract_slice
// CHECK: tensor.extract_slice
// CHECK: linalg.matmul
// CHECK: tensor.insert_slice
// CHECK: scf.yield
// CHECK-NOT: linalg.batch_matmul

// The pass must not reinterpret broadcast/transpose semantics as a plain
// per-batch slice.
// -----
func.func @attention_non_default_maps(
    %lhs: tensor<2x64x32xf16>, %rhs: tensor<2x64x32xf16>,
    %init: tensor<2x32x32xf32>) -> tensor<2x32x32xf32> {
  %result = linalg.batch_matmul
      indexing_maps = [
        affine_map<(b, m, n, k) -> (b, k, m)>,
        affine_map<(b, m, n, k) -> (b, k, n)>,
        affine_map<(b, m, n, k) -> (b, m, n)>]
      ins(%lhs, %rhs : tensor<2x64x32xf16>, tensor<2x64x32xf16>)
      outs(%init : tensor<2x32x32xf32>) -> tensor<2x32x32xf32>
  return %result : tensor<2x32x32xf32>
}

// CHECK-LABEL: func.func @attention_non_default_maps
// CHECK: linalg.batch_matmul
// CHECK-NOT: scf.for
