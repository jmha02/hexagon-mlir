//===-- PlanHexKLMicroWorkspacesPass.cpp - reuse HMX VTCM workspaces -------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// DecomposeHexKLMatmulPass historically created one dynamic VTCM allocation
// for every micro matmul.  That is correct but expensive, and it is especially
// wasteful when attention batch matmuls are lowered into a sequential loop.
// This pass replaces the static workspaces emitted by that pass with one
// function-scope VTCM arena and zero-offset views.
//
// The pass is deliberately narrow:
//   * only allocations marked by DecomposeHexKLMatmulPass are considered;
//   * only static memref<*xi8, 1> workspaces are planned;
//   * functions containing scf.parallel are skipped because one arena would
//     not be safe for concurrent HMX invocations.
//
// The generated micro sequence allocates, computes, copies its result, and
// deallocates before the next sequence starts.  With sequential scf.for
// nesting, the same arena is therefore semantically equivalent to the
// per-matmul allocations while removing repeated VTCM allocator traffic.
//
//===----------------------------------------------------------------------===//

#include "hexagon/Dialect/HexagonMem/IR/HexagonMemDialect.h"
#include "hexagon/Transforms/Transforms.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include <algorithm>

#define DEBUG_TYPE "plan-hexkl-micro-workspaces"

using namespace mlir;
using namespace mlir::hexagon;

#define GEN_PASS_DEF_PLANHEXKLMICROWORKSPACES
#include "hexagon/Transforms/Passes.h.inc"

namespace {

constexpr StringLiteral kWorkspaceMarker = "hexkl.micro_workspace";

struct PlannedWorkspace {
  hexagonmem::AllocOp alloc;
  MemRefType type;
  int64_t sizeInBytes;
};

bool containsParallelRegion(func::FuncOp func) {
  bool found = false;
  func.walk([&](scf::ParallelOp) { found = true; });
  return found;
}

struct PlanHexKLMicroWorkspacesPass
    : public ::impl::PlanHexKLMicroWorkspacesBase<
          PlanHexKLMicroWorkspacesPass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect,
                    hexagonmem::HexagonMemDialect, memref::MemRefDialect,
                    scf::SCFDialect>();
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (containsParallelRegion(func)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "[" DEBUG_TYPE
                 << "] skip function containing scf.parallel\n");
      return;
    }

    SmallVector<PlannedWorkspace, 16> workspaces;
    int64_t arenaSize = 0;
    func.walk([&](hexagonmem::AllocOp alloc) {
      if (!alloc->hasAttr(kWorkspaceMarker))
        return;
      auto type = dyn_cast<MemRefType>(alloc.getBuffer().getType());
      if (!type || type.getMemorySpaceAsInt() != 1 || type.getRank() != 1 ||
          !type.getElementType().isInteger(8) || !type.hasStaticShape()) {
        LLVM_DEBUG(llvm::dbgs()
                   << "[" DEBUG_TYPE
                   << "] leave dynamic or non-byte workspace unchanged\n");
        return;
      }

      int64_t size = type.getNumElements();
      if (size <= 0)
        return;
      workspaces.push_back({alloc, type, size});
      arenaSize = std::max(arenaSize, size);
    });

    if (workspaces.empty())
      return;

    OpBuilder builder(func.getContext());
    builder.setInsertionPointToStart(&func.front());
    auto arenaType = MemRefType::get(
        {arenaSize}, builder.getI8Type(), MemRefLayoutAttrInterface{},
        // Preserve the exact memory-space attribute spelling/type from the
        // generated workspace.  MemRefType verifies the base and view memory
        // spaces by attribute identity, not only by getMemorySpaceAsInt().
        workspaces.front().type.getMemorySpace());
    // Keep this at the HexKL activation alignment.  The CDSP VTCM allocator
    // accepts 2048-byte alignment, while a 4096-byte allocation request is
    // rejected even though the individual 4096-byte workspace slots are
    // valid 2048-byte-aligned addresses.
    auto arena = hexagonmem::AllocOp::create(
        builder, func.getLoc(), arenaType, ValueRange{}, /*alignment=*/2048);
    arena->setAttr("hexkl.micro_workspace_arena", builder.getUnitAttr());

    SmallVector<Operation *, 16> deallocs;
    for (PlannedWorkspace &workspace : workspaces) {
      Operation *alloc = workspace.alloc.getOperation();
      builder.setInsertionPoint(alloc);
      Value offset = arith::ConstantIndexOp::create(builder, alloc->getLoc(), 0);
      // Use the arena-sized descriptor for every view.  The generated
      // micro operations address their own tiles through explicit offsets;
      // the larger descriptor gives all of them the same configuration
      // location at the arena end.
      Value view = memref::ViewOp::create(
          builder, alloc->getLoc(), arenaType, arena.getBuffer(), offset,
          ValueRange{});

      Value oldBuffer = workspace.alloc.getBuffer();
      oldBuffer.replaceAllUsesWith(view);
      for (Operation *user : llvm::make_early_inc_range(view.getUsers())) {
        if (isa<hexagonmem::DeallocOp, memref::DeallocOp>(user))
          deallocs.push_back(user);
      }
      alloc->erase();
    }

    for (Operation *dealloc : deallocs)
      if (dealloc->use_empty())
        dealloc->erase();

    // The arena is function-scoped, so release it on every function return.
    SmallVector<func::ReturnOp, 4> returns;
    func.walk([&](func::ReturnOp ret) { returns.push_back(ret); });
    for (func::ReturnOp ret : returns) {
      builder.setInsertionPoint(ret);
      hexagonmem::DeallocOp::create(builder, ret.getLoc(), arena.getBuffer());
    }

    LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE << "] planned "
                            << workspaces.size() << " workspaces in "
                            << arenaSize << " bytes\n");
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>>
hexagon::createPlanHexKLMicroWorkspacesPass() {
  return std::make_unique<PlanHexKLMicroWorkspacesPass>();
}
