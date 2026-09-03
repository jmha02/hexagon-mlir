// RUN: linalg-hexagon-opt %s --pass-pipeline="builtin.module(func.func(lower-hexkl-matmul-to-macro))" -split-input-file | FileCheck %s

// Macro initialization/finalization has function lifetime in hybrid mode,
// while the HMX lock must be scoped to the macro operation. It must not
// enclose the micro operation.
func.func @mixed_loop(
    %a0 : memref<32x64xf16>, %b0 : memref<64x128xf16>,
    %c0 : memref<32x128xf16>, %a1 : memref<32x64xf16>,
    %b1 : memref<64x128xf16>, %c1 : memref<32x128xf16>) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  scf.for %i = %zero to %two step %one {
    hexkl.matmul ins(%a0, %b0 : memref<32x64xf16>, memref<64x128xf16>)
                 outs(%c0 : memref<32x128xf16>) {hexkl.mode = "macro"}
    hexkl.matmul ins(%a1, %b1 : memref<32x64xf16>, memref<64x128xf16>)
                 outs(%c1 : memref<32x128xf16>) {hexkl.mode = "micro"}
    scf.yield
  }
  return
}

// CHECK-LABEL: func.func @mixed_loop
// CHECK: hexkl.macro_initialize
// CHECK: scf.for
// CHECK: hexkl.macro_lock_hmx
// CHECK: hexkl.macro_mm_f16
// CHECK: hexkl.macro_unlock_hmx
// CHECK: hexkl.matmul
// CHECK-SAME: hexkl.mode = "micro"
// CHECK: hexkl.macro_finalize
// CHECK: return
