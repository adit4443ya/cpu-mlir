//===- ARM64SMEWideningPass.cpp - Pair up fp16 outer products for SME -----===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/cpu-mlir/LICENSE.txt
//
// An fp16 matmul accumulates in f32, one outer product of widened vectors per
// k step:
//
//   for k:  acc += extf(a[k]) x extf(b[k])
//
// SME has an instruction for two such steps, the widening FMOPA
// (za.s += zn.h x zm.h, a sum of two products per element), and the upstream
// arm-sme-outer-product-fusion pass builds it from two chained outer products
// of extended vectors. This pass creates the pairs: it unrolls the k loop by
// two and moves the split of the vectors into ZA tile sized parts before the
// extension. A leftover step (odd k) stays a widened f32 outer product.
//
// It runs after arm-sme-vector-legalization, which creates that split.
//
// The fusion then interleaves each part on its own. TritonARM64SMEInterleave,
// which runs after it, interleaves the whole vectors and splits the result: a
// ZIP1 and a ZIP2 for both parts, instead of four UUNPK and two TRN1.
//===----------------------------------------------------------------------===//
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "OptimizeTritonShared/OptimizeTritonShared.h"

using namespace mlir;
using namespace triton;

#define GEN_PASS_DEF_TRITONARM64SMEWIDENING
#define GEN_PASS_DEF_TRITONARM64SMEINTERLEAVE
#include "OptimizeTritonShared/Passes.h.inc"

namespace {

// scalable.extract(extf(x)) -> extf(scalable.extract(x))
struct SinkScalableExtractThroughExtF
    : public OpRewritePattern<vector::ScalableExtractOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::ScalableExtractOp op,
                                PatternRewriter &rewriter) const override {
    auto ext = op.getSource().getDefiningOp<arith::ExtFOp>();
    if (!ext)
      return failure();
    auto narrowType = cast<VectorType>(op.getType())
                          .clone(getElementTypeOrSelf(ext.getIn().getType()));
    Value narrow = vector::ScalableExtractOp::create(
        rewriter, op.getLoc(), narrowType, ext.getIn(), op.getPos());
    rewriter.replaceOpWithNewOp<arith::ExtFOp>(op, op.getType(), narrow);
    return success();
  }
};

static bool isWidenedF16(Value value) {
  auto ext = value.getDefiningOp<arith::ExtFOp>();
  return ext && getElementTypeOrSelf(ext.getIn().getType()).isF16() &&
         getElementTypeOrSelf(ext.getType()).isF32();
}

// Whether each iteration of `loop` does nothing but add one outer product of
// widened fp16 vectors to each of its loop-carried ZA tiles.
static bool accumulatesWidenedOuterProducts(scf::ForOp loop) {
  if (loop.getNumRegionIterArgs() == 0)
    return false;
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  for (auto [value, iterArg] :
       llvm::zip_equal(yield.getOperands(), loop.getRegionIterArgs())) {
    auto product = value.getDefiningOp<vector::OuterProductOp>();
    if (!product || product.getAcc() != iterArg ||
        product.getKind() != vector::CombiningKind::ADD ||
        !isWidenedF16(product.getLhs()) || !isWidenedF16(product.getRhs()))
      return false;
  }
  return true;
}

struct TritonARM64SMEWideningPass
    : public ::impl::TritonARM64SMEWideningBase<TritonARM64SMEWideningPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<SinkScalableExtractThroughExtF>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();

    SmallVector<scf::ForOp> loops;
    getOperation().walk([&](scf::ForOp loop) {
      if (accumulatesWidenedOuterProducts(loop))
        loops.push_back(loop);
    });
    for (scf::ForOp loop : loops)
      (void)loopUnrollByFactor(loop, 2);
  }
};

// interleave(scalable.extract(a)[p], scalable.extract(b)[p])
//   -> scalable.extract(interleave(a, b))[2 * p]
struct InterleaveBeforeScalableExtract
    : public OpRewritePattern<vector::InterleaveOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::InterleaveOp op,
                                PatternRewriter &rewriter) const override {
    auto lhs = op.getLhs().getDefiningOp<vector::ScalableExtractOp>();
    auto rhs = op.getRhs().getDefiningOp<vector::ScalableExtractOp>();
    if (!lhs || !rhs || lhs.getPos() != rhs.getPos() ||
        lhs.getSource().getType() != rhs.getSource().getType() ||
        !cast<VectorType>(lhs.getSource().getType()).isScalable())
      return failure();
    Value whole = vector::InterleaveOp::create(rewriter, op.getLoc(),
                                               lhs.getSource(), rhs.getSource());
    rewriter.replaceOpWithNewOp<vector::ScalableExtractOp>(
        op, op.getType(), whole, 2 * lhs.getPos());
    return success();
  }
};

struct TritonARM64SMEInterleavePass
    : public ::impl::TritonARM64SMEInterleaveBase<
          TritonARM64SMEInterleavePass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<InterleaveBeforeScalableExtract>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>>
triton::createTritonARM64SMEInterleavePass() {
  return std::make_unique<TritonARM64SMEInterleavePass>();
}

std::unique_ptr<OperationPass<func::FuncOp>>
triton::createTritonARM64SMEWideningPass() {
  return std::make_unique<TritonARM64SMEWideningPass>();
}
