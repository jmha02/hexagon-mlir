// RUN: linalg-hexagon-opt %s -plan-hexkl-micro-workspaces | FileCheck %s

// Static micro workspaces are sequential in the generated scf.for path.  The
// planner therefore keeps one function-scope arena sized for the largest
// workspace and exposes each original allocation as a zero-offset view.
func.func @reuse_static_workspaces() {
  %first = hexagonmem.alloc() {hexkl.micro_workspace}
      : memref<36864xi8, 1>
  hexagonmem.dealloc %first : memref<36864xi8, 1>
  %second = hexagonmem.alloc() {hexkl.micro_workspace}
      : memref<16384xi8, 1>
  hexagonmem.dealloc %second : memref<16384xi8, 1>
  return
}

// CHECK-LABEL: func.func @reuse_static_workspaces
// CHECK: %[[ARENA:.*]] = hexagonmem.alloc() {alignment = 2048 : i64, hexkl.micro_workspace_arena} : memref<36864xi8, 1>
// CHECK-COUNT-2: memref.view %[[ARENA]]
// CHECK-NOT: hexkl.micro_workspace}
// CHECK-COUNT-1: hexagonmem.dealloc %[[ARENA]]

// The accumulator-read configuration can depend on the micro matmul shape.
// Workspace arena reuse must therefore preserve each setup operation even
// when the original workspaces have different sizes.
func.func @reuse_static_workspaces_with_setup() {
  %first = hexagonmem.alloc() {hexkl.micro_workspace}
      : memref<36864xi8, 1>
  hexkl.micro_hmx_setup_acc_read_f16(%first) : memref<36864xi8, 1>
  hexagonmem.dealloc %first : memref<36864xi8, 1>
  %second = hexagonmem.alloc() {hexkl.micro_workspace}
      : memref<16384xi8, 1>
  hexkl.micro_hmx_setup_acc_read_f16(%second) : memref<16384xi8, 1>
  hexagonmem.dealloc %second : memref<16384xi8, 1>
  return
}

// CHECK-LABEL: func.func @reuse_static_workspaces_with_setup
// CHECK: %[[ARENA2:.*]] = hexagonmem.alloc() {alignment = 2048 : i64, hexkl.micro_workspace_arena} : memref<36864xi8, 1>
// CHECK: %[[VIEW2:.*]] = memref.view %[[ARENA2]][{{.*}}] : memref<36864xi8, 1> to memref<36864xi8, 1>
// CHECK: hexkl.micro_hmx_setup_acc_read_f16(%[[VIEW2]]) : memref<36864xi8, 1>
// CHECK: %[[VIEW3:.*]] = memref.view %[[ARENA2]][{{.*}}] : memref<36864xi8, 1> to memref<36864xi8, 1>
// CHECK: hexkl.micro_hmx_setup_acc_read_f16(%[[VIEW3]]) : memref<36864xi8, 1>
// CHECK: hexagonmem.dealloc %[[ARENA2]] : memref<36864xi8, 1>
