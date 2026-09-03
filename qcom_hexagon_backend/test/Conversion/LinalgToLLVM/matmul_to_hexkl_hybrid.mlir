// RUN: linalg-hexagon-opt %s -pass-pipeline='builtin.module(func.func(matmul-to-hexkl{mode=hybrid}))' -split-input-file | FileCheck %s

// Constant, shape-compatible weights use the macro marker.
func.func @hybrid_constant(%arg0: tensor<32x64xf16>) -> tensor<32x128xf16> {
  %weights = arith.constant dense<1.0> : tensor<64x128xf16>
  %init = tensor.empty() : tensor<32x128xf16>
  %result = linalg.matmul ins(%arg0, %weights : tensor<32x64xf16>, tensor<64x128xf16>)
                          outs(%init : tensor<32x128xf16>) -> tensor<32x128xf16>
  return %result : tensor<32x128xf16>
}

// CHECK-LABEL: func.func @hybrid_constant
// CHECK: hexkl.matmul
// CHECK-SAME: hexkl.mode = "macro"

// Runtime weights use the micro marker.
// -----
func.func @hybrid_runtime(%arg0: tensor<32x64xf16>, %weights: tensor<64x128xf16>)
    -> tensor<32x128xf16> {
  %init = tensor.empty() : tensor<32x128xf16>
  %result = linalg.matmul ins(%arg0, %weights : tensor<32x64xf16>, tensor<64x128xf16>)
                          outs(%init : tensor<32x128xf16>) -> tensor<32x128xf16>
  return %result : tensor<32x128xf16>
}

// CHECK-LABEL: func.func @hybrid_runtime
// CHECK: hexkl.matmul
// CHECK-SAME: hexkl.mode = "micro"

// The vocabulary projection is constant but too wide for the macro API, so
// hybrid mode safely falls back to micro.
// -----
func.func @hybrid_wide_constant(%arg0: tensor<32x64xf16>)
    -> tensor<32x5184xf16> {
  %weights = arith.constant dense<1.0> : tensor<64x5184xf16>
  %init = tensor.empty() : tensor<32x5184xf16>
  %result = linalg.matmul ins(%arg0, %weights : tensor<32x64xf16>, tensor<64x5184xf16>)
                          outs(%init : tensor<32x5184xf16>) -> tensor<32x5184xf16>
  return %result : tensor<32x5184xf16>
}

// CHECK-LABEL: func.func @hybrid_wide_constant
// CHECK: hexkl.matmul
// CHECK-SAME: hexkl.mode = "micro"
