//===- ElementwiseFusionPass.cpp - Elementwise fusion without recompute ---===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/cpu-mlir/LICENSE.txt
//
// Upstream linalg-fuse-elementwise-ops with one extra rule: a producer that
// computes something is not fused into a consumer that reads it through a
// broadcasting indexing map. Fusing it would recompute the producer once per
// broadcast element instead of once per producer element.
//
// Example (torch RMSNorm, 128x768): the per-row scale
//   rsqrt(sum / 768 + eps)          on tensor<128x1xf32>
// is read by the normalize generic through (d0, d1) -> (d0, 0). Upstream fuses
// it, so the division, add and rsqrt run 128 * 768 times instead of 128.
//
// Producers that only move data (a broadcast whose body is just linalg.yield,
// or a fill) are still fused: there is nothing to recompute, and fusing them
// avoids a temporary.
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

// Whether fusing the producer of `fusedOperand` into its consumer would
// recompute the producer: the consumer reads the operand through a map that
// is not a permutation (it drops or fixes loop dimensions, i.e. broadcasts),
// and the producer computes something.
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

struct TritonARM64ElementwiseFusionPass
    : public ::impl::TritonARM64ElementwiseFusionBase<
          TritonARM64ElementwiseFusionPass> {
  void runOnOperation() override {
    Operation *op = getOperation();
    MLIRContext *context = op->getContext();
    RewritePatternSet patterns(context);

    // Same control as upstream, used for the reshape and constant folds.
    linalg::ControlFusionFn defaultControlFn = [](OpOperand *fusedOperand) {
      Operation *producer = fusedOperand->get().getDefiningOp();
      return producer && producer->hasOneUse();
    };
    linalg::ControlFusionFn elementwiseControlFn =
        [&](OpOperand *fusedOperand) {
          if (!defaultControlFn(fusedOperand))
            return false;
          if (fusionRecomputes(fusedOperand)) {
            DBG("not fusing into broadcast read: "
                << *fusedOperand->getOwner());
            return false;
          }
          return true;
        };

    // Everything below mirrors upstream LinalgElementwiseOpFusionPass.
    linalg::populateElementwiseOpsFusionPatterns(patterns,
                                                 elementwiseControlFn);
    linalg::populateFoldReshapeOpsByExpansionPatterns(patterns,
                                                      defaultControlFn);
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
triton::createTritonARM64ElementwiseFusionPass() {
  return std::make_unique<TritonARM64ElementwiseFusionPass>();
}
