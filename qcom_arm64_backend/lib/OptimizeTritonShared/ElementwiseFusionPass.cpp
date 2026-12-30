//===- ElementwiseFusionPass.cpp - Elementwise fusion without recompute ---===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/cpu-mlir/LICENSE.txt
//
// Upstream linalg-fuse-elementwise-ops, except that a producer that computes
// something is not fused into a consumer that reads it through a map that is
// not a permutation (a broadcast, or an operand of a contraction). That would
// recompute the producer for every loop the map drops, e.g. the per-row rsqrt
// of a norm once per element, or the attention scale once per k step.
// Producers that only move data (broadcasts, fills) are still fused.
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/Support/Debug.h"

#include "OptimizeTritonShared/OptimizeTritonShared.h"

#define DEBUG_TYPE "triton-arm64-elementwise-fusion"

#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define DBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using namespace mlir::triton;

#define GEN_PASS_DEF_TRITONARM64ELEMENTWISEFUSION
#include "OptimizeTritonShared/Passes.h.inc"

namespace {

// Whether the body of `op` does more than yield (part of) its inputs.
static bool computesSomething(linalg::LinalgOp op) {
  return !op.getBlock()->without_terminator().empty();
}

// Whether fusing the producer of `fusedOperand` would recompute it: the
// consumer's map for it is not a permutation and the producer computes.
static bool fusionRecomputes(OpOperand *fusedOperand) {
  auto consumer = dyn_cast<linalg::LinalgOp>(fusedOperand->getOwner());
  auto producer = fusedOperand->get().getDefiningOp<linalg::LinalgOp>();
  if (!consumer || !producer)
    return false;
  AffineMap map = consumer.getMatchingIndexingMap(fusedOperand);
  if (map.isPermutation())
    return false;
  return computesSomething(producer);
}

// Whether `op` is a named contraction, e.g. linalg.matmul.
static bool isNamedContraction(Operation *op) {
  auto linalgOp = dyn_cast_or_null<linalg::LinalgOp>(op);
  return linalgOp && !isa<linalg::GenericOp>(op) &&
         linalg::isaContractionOpInterface(linalgOp);
}

struct TritonARM64ElementwiseFusionPass
    : public ::impl::TritonARM64ElementwiseFusionBase<
          TritonARM64ElementwiseFusionPass> {
  using TritonARM64ElementwiseFusionBase::TritonARM64ElementwiseFusionBase;

  void runOnOperation() override {
    Operation *op = getOperation();
    MLIRContext *context = op->getContext();
    RewritePatternSet patterns(context);

    // Same control as upstream, used for the constant folds.
    linalg::ControlFusionFn defaultControlFn = [](OpOperand *fusedOperand) {
      Operation *producer = fusedOperand->get().getDefiningOp();
      return producer && producer->hasOneUse();
    };
    // Folding a reshape into a named contraction turns it into a generic with
    // more dims, and then e.g. a layernorm is fused into it. On SME that costs
    // the mmt4d lowering, so the reshape stays.
    linalg::ControlFusionFn reshapeControlFn = [&](OpOperand *fusedOperand) {
      if (vectorExt == SME &&
          (isNamedContraction(fusedOperand->getOwner()) ||
           isNamedContraction(fusedOperand->get().getDefiningOp())))
        return false;
      return defaultControlFn(fusedOperand);
    };
    linalg::ControlFusionFn elementwiseControlFn =
        [&](OpOperand *fusedOperand) {
          if (!defaultControlFn(fusedOperand))
            return false;
          if (fusionRecomputes(fusedOperand)) {
            DBG("not fusing, would recompute: "
                << *fusedOperand->getOwner());
            return false;
          }
          return true;
        };

    // Everything below mirrors upstream LinalgElementwiseOpFusionPass.
    linalg::populateElementwiseOpsFusionPatterns(patterns,
                                                 elementwiseControlFn);
    linalg::populateFoldReshapeOpsByExpansionPatterns(patterns,
                                                      reshapeControlFn);
    tensor::populateBubbleUpExpandShapePatterns(patterns);

    affine::AffineApplyOp::getCanonicalizationPatterns(patterns, context);
    linalg::GenericOp::getCanonicalizationPatterns(patterns, context);
    tensor::ExpandShapeOp::getCanonicalizationPatterns(patterns, context);
    tensor::CollapseShapeOp::getCanonicalizationPatterns(patterns, context);
    context->getLoadedDialect<linalg::LinalgDialect>()
        ->getCanonicalizationPatterns(patterns);

    linalg::populateConstantFoldLinalgOperations(patterns, defaultControlFn);

    (void)applyPatternsGreedily(op, std::move(patterns),
                                GreedyRewriteConfig().setUseTopDownTraversal());
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
triton::createTritonARM64ElementwiseFusionPass(
    const TritonARM64ElementwiseFusionOptions &options) {
  return std::make_unique<TritonARM64ElementwiseFusionPass>(options);
}
