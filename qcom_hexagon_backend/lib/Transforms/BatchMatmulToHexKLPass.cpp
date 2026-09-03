//===-- BatchMatmulToHexKLPass.cpp - batch matmul to HMX candidates --------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Lower a default-layout, static linalg.batch_matmul to a loop of rank-2
// linalg.matmul operations.  MatmulToHexKLPass can then select the rank-2
// operations for HexKL lowering.
//
// This is deliberately an opt-in transformation.  The HexKL macro API needs
// a compile-time constant RHS, so runtime attention operands cannot use that
// API.  In micro mode the generated rank-2 operations are candidates for the
// existing runtime-operand HMX path.  Broadcast and transpose maps are left
// untouched because slicing those maps requires a different lowering.
//
//===----------------------------------------------------------------------===//

#include "hexagon/Transforms/Transforms.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;
using namespace mlir::hexagon;

#define GEN_PASS_DEF_BATCHMATMULTOHEXKL
#include "hexagon/Transforms/Passes.h.inc"

namespace {

struct BatchMatmulToHexKL final
    : public OpRewritePattern<linalg::BatchMatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::BatchMatmulOp op,
                                PatternRewriter &rewriter) const override {
    if (op.hasUserDefinedMaps())
      return rewriter.notifyMatchFailure(
          op, "broadcast and transpose indexing maps are not supported");

    if (op.getInputs().size() != 2 || op.getOutputs().size() != 1 ||
        op.getResults().size() != 1)
      return rewriter.notifyMatchFailure(op, "expected two inputs and one output");

    Value lhs = op.getDpsInputOperand(0)->get();
    Value rhs = op.getDpsInputOperand(1)->get();
    Value output = op.getDpsInitOperand(0)->get();
    auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
    auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
    auto outputType = dyn_cast<RankedTensorType>(output.getType());
    if (!lhsType || !rhsType || !outputType)
      return rewriter.notifyMatchFailure(op, "expected ranked tensor operands");

    if (lhsType.getRank() != 3 || rhsType.getRank() != 3 ||
        outputType.getRank() != 3)
      return rewriter.notifyMatchFailure(op, "expected three-dimensional tensors");

    if (!lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
        !outputType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic shapes are not supported");

    if (lhsType.getEncoding() || rhsType.getEncoding() ||
        outputType.getEncoding())
      return rewriter.notifyMatchFailure(op, "encoded tensors are not supported");

    if (!lhsType.getElementType().isF16() ||
        !rhsType.getElementType().isF16() ||
        (!outputType.getElementType().isF16() &&
         !outputType.getElementType().isF32()))
      return rewriter.notifyMatchFailure(
          op, "expected f16 inputs and an f16 or f32 output");

    int64_t batch = lhsType.getShape()[0];
    int64_t m = lhsType.getShape()[1];
    int64_t k = lhsType.getShape()[2];
    int64_t rhsBatch = rhsType.getShape()[0];
    int64_t rhsK = rhsType.getShape()[1];
    int64_t n = rhsType.getShape()[2];
    if (batch <= 1)
      return rewriter.notifyMatchFailure(op, "batch dimension is already scalar");
    if (rhsBatch != batch || rhsK != k || outputType.getShape()[0] != batch ||
        outputType.getShape()[1] != m || outputType.getShape()[2] != n)
      return rewriter.notifyMatchFailure(op, "incompatible batch matmul shapes");

    Location loc = op.getLoc();
    auto indexAttr = [&](int64_t value) -> OpFoldResult {
      return rewriter.getIndexAttr(value);
    };
    Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value batchBound = arith::ConstantIndexOp::create(rewriter, loc, batch);

    auto lhsSliceType = RankedTensorType::get({m, k}, lhsType.getElementType());
    auto rhsSliceType = RankedTensorType::get({k, n}, rhsType.getElementType());
    auto outputSliceType =
        RankedTensorType::get({m, n}, outputType.getElementType());

    auto loop = scf::ForOp::create(
        rewriter, loc, zero, batchBound, one, ValueRange{output},
        [](OpBuilder &, Location, Value, ValueRange) {});

    rewriter.setInsertionPointToEnd(loop.getBody());
    Value iv = loop.getInductionVar();
    SmallVector<OpFoldResult> lhsOffsets{iv, indexAttr(0), indexAttr(0)};
    SmallVector<OpFoldResult> rhsOffsets{iv, indexAttr(0), indexAttr(0)};
    SmallVector<OpFoldResult> outputOffsets{iv, indexAttr(0), indexAttr(0)};
    SmallVector<OpFoldResult> lhsSizes{indexAttr(1), indexAttr(m), indexAttr(k)};
    SmallVector<OpFoldResult> rhsSizes{indexAttr(1), indexAttr(k), indexAttr(n)};
    SmallVector<OpFoldResult> outputSizes{indexAttr(1), indexAttr(m), indexAttr(n)};
    SmallVector<OpFoldResult> strides(3, indexAttr(1));

    Value lhsSlice = tensor::ExtractSliceOp::create(
        rewriter, loc, lhsSliceType, lhs, lhsOffsets, lhsSizes, strides);
    Value rhsSlice = tensor::ExtractSliceOp::create(
        rewriter, loc, rhsSliceType, rhs, rhsOffsets, rhsSizes, strides);
    Value loopOutput = loop.getRegionIterArgs()[0];
    Value outputSlice = tensor::ExtractSliceOp::create(
        rewriter, loc, outputSliceType, loopOutput, outputOffsets, outputSizes,
        strides);
    Value matmul = linalg::MatmulOp::create(
        rewriter, loc, TypeRange{outputSliceType},
        ValueRange{lhsSlice, rhsSlice}, ValueRange{outputSlice})
                     .getResult(0);
    Value nextOutput = tensor::InsertSliceOp::create(
        rewriter, loc, matmul, loopOutput, outputOffsets, outputSizes, strides);
    scf::YieldOp::create(rewriter, loc, nextOutput);

    rewriter.replaceOp(op, loop.getResults());
    return success();
  }
};

struct BatchMatmulToHexKLPass
    : public ::impl::BatchMatmulToHexKLBase<BatchMatmulToHexKLPass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<func::FuncDialect, arith::ArithDialect,
                    linalg::LinalgDialect, scf::SCFDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<BatchMatmulToHexKL>(patterns.getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>>
hexagon::createBatchMatmulToHexKLPass() {
  return std::make_unique<BatchMatmulToHexKLPass>();
}
