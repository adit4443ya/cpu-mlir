//===- ARM64MatmulToMmt4DPass.cpp -----------------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/cpu-mlir/LICENSE.txt
//
// This file implements the conversion of linalg.matmul to a sequence of
// linalg.pack, linalg.mmt4d, and linalg.unpack operations.
//===----------------------------------------------------------------------===//
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "OptimizeTritonShared/OptimizeTritonShared.h"

#define DEBUG_TYPE "triton-arm64-matmul-to-mmt4d"

#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define DBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using namespace triton;
using namespace mlir::linalg;

#define GEN_PASS_DEF_TRITONARM64MATMULTOMMT4D
#include "OptimizeTritonShared/Passes.h.inc"

namespace {

struct LowerPackPattern : public OpRewritePattern<PackOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(PackOp packOp,
                                PatternRewriter &rewriter) const override {
    FailureOr<LowerPackResult> lowered =
        linalg::lowerPack(rewriter, packOp,
                          /*lowerPadLikeWithInsertSlice*/false);
    if (failed(lowered))
      return failure();
    if (lowered->transposeOp)
      lowered->transposeOp->setAttr(kPackTransposeAttr, rewriter.getUnitAttr());
    return success();
  }
};

struct LowerUnPackPattern : public OpRewritePattern<UnPackOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(UnPackOp unPackOp,
                                PatternRewriter &rewriter) const override {
    return linalg::lowerUnPack(rewriter, unPackOp,
                             /*lowerUnpadLikeWithInsertSlice*/false);
  }
};

// In a loop that accumulates a matmul into a loop-carried tensor, block
// packing packs the accumulator at the start of every iteration and unpacks it
// at the end. Such a loop comes from the kernel itself, not from tiling later in
// our pipeline: a Triton matmul is blocked by the programmer, so each program
// runs a k-loop over BLOCK_K strips with `acc += tl.dot(a, b)` on a
// BLOCK_M x BLOCK_N block, and every tl.dot becomes a linalg.matmul inside that
// loop. Block packing then rewrites each linalg.matmul into pack + mmt4d +
// unpack in place:
//
//   scf.for ... iter_args(%acc = %init) {
//     %p = linalg.pack %acc ...
//     %r = linalg.mmt4d ins(...) outs(%p)
//     %u = linalg.unpack %r into %acc
//     scf.yield %u
//   }
//
// Carry the packed tensor instead, so that the accumulator is packed once
// before the loop and unpacked once after it.
static LogicalResult hoistPackedAccumulator(RewriterBase &rewriter,
                                            scf::ForOp loop, unsigned idx) {
  BlockArgument iterArg = loop.getRegionIterArg(idx);
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  auto unpack = yield.getOperand(idx).getDefiningOp<linalg::UnPackOp>();
  if (!unpack || !unpack->hasOneUse() || unpack->getBlock() != loop.getBody())
    return failure();

  // The accumulator may only be packed (once) and be the unpack destination.
  linalg::PackOp pack;
  for (OpOperand &use : iterArg.getUses()) {
    auto user = dyn_cast<linalg::PackOp>(use.getOwner());
    if (user && !pack && use.get() == user.getSource()) {
      pack = user;
      continue;
    }
    if (use.getOwner() == unpack.getOperation() &&
        &use == &unpack.getDestMutable())
      continue;
    return failure();
  }
  // With padding, the unpack drops the padded rows and the next pack refills
  // them with the padding value, which the packed tensor would not do.
  if (!pack || pack.getPaddingValue())
    return failure();
  // The unpack must undo exactly this pack.
  if (pack.getDestType() != unpack.getSourceType())
    return failure();
  if (!pack.getDestType().hasStaticShape() ||
      !unpack.getDestType().hasStaticShape())
    return failure();
  if (pack.getInnerDimsPos() != unpack.getInnerDimsPos() ||
      pack.getOuterDimsPerm() != unpack.getOuterDimsPerm())
    return failure();
  // Only static inner tiles, the same on both.
  if (!pack.getInnerTiles().empty() || !unpack.getInnerTiles().empty() ||
      pack.getStaticInnerTiles() != unpack.getStaticInnerTiles())
    return failure();

  Location loc = loop.getLoc();
  ShapedType packedType = pack.getDestType();
  ShapedType unpackedType = unpack.getDestType();

  // Pack the initial value before the loop.
  rewriter.setInsertionPoint(loop);
  Value packDest = tensor::EmptyOp::create(rewriter, loc, packedType.getShape(),
                                           packedType.getElementType());
  IRMapping packMapping;
  packMapping.map(pack.getSource(), loop.getInitArgs()[idx]);
  packMapping.map(pack.getDest(), packDest);
  Value packedInit = rewriter.clone(*pack, packMapping)->getResult(0);

  SmallVector<Value> inits(loop.getInitArgs());
  inits[idx] = packedInit;
  auto newLoop = scf::ForOp::create(
      rewriter, loc, loop.getLowerBound(), loop.getUpperBound(),
      loop.getStep(), inits, [](OpBuilder &, Location, Value, ValueRange) {},
      loop.getUnsignedCmp());
  newLoop->setDiscardableAttrs(loop->getDiscardableAttrDictionary());

  // Unpack the final value after the loop.
  rewriter.setInsertionPointAfter(newLoop);
  Value unpackDest = tensor::EmptyOp::create(
      rewriter, loc, unpackedType.getShape(), unpackedType.getElementType());
  IRMapping unpackMapping;
  unpackMapping.map(unpack.getSource(), newLoop.getResult(idx));
  unpackMapping.map(unpack.getDest(), unpackDest);
  Value result = rewriter.clone(*unpack, unpackMapping)->getResult(0);

  // Move the body over: yield the packed result, use the packed iter_arg.
  rewriter.modifyOpInPlace(
      yield, [&] { yield.setOperand(idx, unpack.getSource()); });
  rewriter.eraseOp(unpack);
  Block *newBody = newLoop.getBody();
  rewriter.mergeBlocks(loop.getBody(), newBody, newBody->getArguments());
  rewriter.replaceAllUsesWith(pack.getResult(), newLoop.getRegionIterArg(idx));
  rewriter.eraseOp(pack);

  SmallVector<Value> results(newLoop.getResults());
  results[idx] = result;
  rewriter.replaceOp(loop, results);
  return success();
}

static void hoistPackedAccumulators(Operation *root) {
  IRRewriter rewriter(root->getContext());
  SmallVector<scf::ForOp> loops;
  root->walk([&](scf::ForOp loop) { loops.push_back(loop); });
  for (scf::ForOp loop : loops) {
    for (unsigned idx = 0; idx < loop.getNumRegionIterArgs(); ++idx) {
      if (succeeded(hoistPackedAccumulator(rewriter, loop, idx))) {
        DBG("hoisted the packing of accumulator #" << idx);
        break; // `loop` was replaced
      }
    }
  }
}

// Upstream generic specialization, except for contractions with more than one
// batch dim (e.g. a 4-D torch.matmul). Upstream turns them into
// linalg.batch_matmul, which has a single batch dim, so the op fails to verify.
// They stay generics.
struct SpecializeGenericOpPattern : public LinalgSpecializationPattern {
  using LinalgSpecializationPattern::LinalgSpecializationPattern;

  LogicalResult matchAndRewrite(GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (isaContractionOpInterface(op)) {
      FailureOr<ContractionDimensions> dims = inferContractionDims(op);
      if (succeeded(dims) && dims->batch.size() > 1)
        return rewriter.notifyMatchFailure(op, "more than one batch dim");
    }
    return LinalgSpecializationPattern::matchAndRewrite(op, rewriter);
  }
};

// A linalg.generic that casts every element of `input` to `elementType`.
static Value castElements(OpBuilder &b, Location loc, Value input,
                          Type elementType) {
  auto type = cast<RankedTensorType>(input.getType());
  Value empty = tensor::EmptyOp::create(
      b, loc, tensor::getMixedSizes(b, loc, input), elementType);
  AffineMap id = b.getMultiDimIdentityMap(type.getRank());
  SmallVector<utils::IteratorType> loops(type.getRank(),
                                         utils::IteratorType::parallel);
  bool widen = elementType.getIntOrFloatBitWidth() >
               type.getElementType().getIntOrFloatBitWidth();
  return GenericOp::create(
             b, loc, empty.getType(), input, empty, ArrayRef<AffineMap>{id, id},
             loops,
             [&](OpBuilder &nested, Location l, ValueRange args) {
               Value v = widen ? arith::ExtFOp::create(nested, l, elementType,
                                                       args[0])
                                     .getResult()
                               : arith::TruncFOp::create(nested, l, elementType,
                                                         args[0])
                                     .getResult();
               linalg::YieldOp::create(nested, l, v);
             })
      .getResult(0);
}

// If the elements of `value` are f16 values extended to f32 by the producer,
// returns the f16 tensor. With a null `rewriter` it only checks and returns
// `value`. The producer may compute the f16 value, e.g. the
// truncf of an fp16 layernorm, and a collapse_shape may follow it.
static Value getF16Source(RewriterBase *rewriter, Value value) {
  if (auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>()) {
    Value source = getF16Source(rewriter, collapse.getSrc());
    if (!source || !rewriter)
      return source;
    auto type = cast<RankedTensorType>(collapse.getType());
    return tensor::CollapseShapeOp::create(
        *rewriter, collapse.getLoc(),
        type.clone(getElementTypeOrSelf(source.getType())), source,
        collapse.getReassociation());
  }
  auto producer = value.getDefiningOp<GenericOp>();
  if (!producer || producer->getNumResults() != 1 ||
      producer.getNumReductionLoops() != 0)
    return nullptr;
  auto yield = cast<linalg::YieldOp>(producer.getBody()->getTerminator());
  auto ext = yield.getOperand(0).getDefiningOp<arith::ExtFOp>();
  if (!ext || !ext.getIn().getType().isF16() || !ext.getType().isF32())
    return nullptr;
  // The init must not be read, since its type changes.
  BlockArgument initArg = producer.getRegionOutputArgs().front();
  if (!initArg.use_empty())
    return nullptr;

  // Only the extension: use its input.
  auto arg = dyn_cast<BlockArgument>(ext.getIn());
  if (arg && arg.getOwner() == producer.getBody()) {
    OpOperand *input = producer.getMatchingOpOperand(arg);
    if (producer.getMatchingIndexingMap(input).isIdentity() &&
        producer.getMatchingIndexingMap(producer.getDpsInitOperand(0))
            .isIdentity())
      return input->get();
  }
  // Otherwise compute the f16 value only, unless something else needs the f32.
  if (!producer->hasOneUse())
    return nullptr;
  if (!rewriter)
    return value;
  OpBuilder::InsertionGuard guard(*rewriter);
  rewriter->setInsertionPoint(producer);
  Location loc = producer.getLoc();
  Value init = producer.getDpsInits()[0];
  Value empty = tensor::EmptyOp::create(
      *rewriter, loc, tensor::getMixedSizes(*rewriter, loc, init),
      ext.getIn().getType());
  auto narrow = GenericOp::create(
      *rewriter, loc, empty.getType(), producer.getDpsInputs(), empty,
      producer.getIndexingMapsArray(), producer.getIteratorTypesArray(),
      [&](OpBuilder &b, Location l, ValueRange args) {
        IRMapping mapping;
        mapping.map(producer.getBody()->getArguments(), args);
        for (Operation &op : producer.getBody()->without_terminator())
          if (&op != ext.getOperation())
            b.clone(op, mapping);
        linalg::YieldOp::create(b, l, mapping.lookupOrDefault(ext.getIn()));
      });
  return narrow.getResult(0);
}

// matmul(extf(a), extf(b)) -> matmul(a, b) with an f32 accumulator, for SME.
// torch-mlir extends the fp16 weights before every matmul, which writes an f32
// copy of them on every run. The widening FMOPA takes the f16 values.
template <typename MatmulLikeOp>
struct FoldExtFIntoMatmul : public OpRewritePattern<MatmulLikeOp> {
  using OpRewritePattern<MatmulLikeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MatmulLikeOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() || op.hasUserDefinedMaps())
      return failure();
    if (!getF16Source(nullptr, op.getInputs()[0]) ||
        !getF16Source(nullptr, op.getInputs()[1]))
      return rewriter.notifyMatchFailure(op, "inputs are not extended f16");
    Value lhs = getF16Source(&rewriter, op.getInputs()[0]);
    Value rhs = op.getInputs()[0] == op.getInputs()[1]
                    ? lhs
                    : getF16Source(&rewriter, op.getInputs()[1]);
    rewriter.modifyOpInPlace(op, [&] {
      op.getInputsMutable()[0].set(lhs);
      op.getInputsMutable()[1].set(rhs);
    });
    // The body multiplies f32 values: build it again for f16 inputs.
    auto mixed = MatmulLikeOp::create(rewriter, op.getLoc(),
                                      op->getResultTypes(), op.getInputs(),
                                      op.getOutputs());
    rewriter.replaceOp(op, mixed->getResults());
    return success();
  }
};

// An fp16 matmul with an fp16 accumulator (tl.dot of f16 blocks) accumulates
// in f32 on SME. An f16 ZA tile needs FMOPA (non-widening), which is
// FEAT_SME_F16F16 and not part of the base SME.
struct WidenF16Accumulator : public OpRewritePattern<MatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(MatmulOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() || op.hasUserDefinedMaps())
      return failure();
    auto isF16 = [](Value v) {
      return getElementTypeOrSelf(v.getType()).isF16();
    };
    if (!isF16(op.getInputs()[0]) || !isF16(op.getInputs()[1]) ||
        !isF16(op.getOutputs()[0]))
      return failure();
    Location loc = op.getLoc();
    Value acc = castElements(rewriter, loc, op.getOutputs()[0],
                             rewriter.getF32Type());
    auto wide = MatmulOp::create(rewriter, loc, TypeRange{acc.getType()},
                                 op.getInputs(), ValueRange{acc});
    rewriter.replaceOp(op, castElements(rewriter, loc, wide->getResult(0),
                                        rewriter.getF16Type()));
    return success();
  }
};

// batch_matmul -> a loop over the batch dim with one matmul each, for SME: the
// tiling and vectorization for ZA handle linalg.mmt4d, not batch_mmt4d. The
// batches are, for example, the heads of an attention block.
struct UnrollBatchMatmul : public OpRewritePattern<BatchMatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(BatchMatmulOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() || op.hasUserDefinedMaps())
      return failure();
    Location loc = op.getLoc();
    Value init = op.getOutputs()[0];
    // The slice of one batch, without the batch dim.
    auto batchSlice = [&](OpBuilder &b, Value tensor, Value batch) {
      SmallVector<OpFoldResult> offsets(3, b.getIndexAttr(0));
      SmallVector<OpFoldResult> strides(3, b.getIndexAttr(1));
      SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(b, loc, tensor);
      offsets[0] = batch;
      sizes[0] = b.getIndexAttr(1);
      return std::make_tuple(offsets, sizes, strides);
    };
    auto extract = [&](OpBuilder &b, Value tensor, Value batch) -> Value {
      auto [offsets, sizes, strides] = batchSlice(b, tensor, batch);
      auto type = cast<RankedTensorType>(tensor.getType());
      auto sliceType = RankedTensorType::get(type.getShape().drop_front(),
                                             type.getElementType());
      return tensor::ExtractSliceOp::create(b, loc, sliceType, tensor, offsets,
                                            sizes, strides);
    };
    Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value numBatches = tensor::DimOp::create(rewriter, loc, init, 0);
    auto loop = scf::ForOp::create(
        rewriter, loc, zero, numBatches, one, init,
        [&](OpBuilder &b, Location, Value batch, ValueRange args) {
          Value lhs = extract(b, op.getInputs()[0], batch);
          Value rhs = extract(b, op.getInputs()[1], batch);
          Value acc = extract(b, args[0], batch);
          Value result = MatmulOp::create(b, loc, TypeRange{acc.getType()},
                                          ValueRange{lhs, rhs}, ValueRange{acc})
                             ->getResult(0);
          auto [offsets, sizes, strides] = batchSlice(b, args[0], batch);
          Value next = tensor::InsertSliceOp::create(b, loc, result, args[0],
                                                     offsets, sizes, strides);
          scf::YieldOp::create(b, loc, next);
        });
    rewriter.replaceOp(op, loop.getResults());
    return success();
  }
};

struct TritonARM64MatmulToMmt4DPass
    : public ::impl::TritonARM64MatmulToMmt4DBase<TritonARM64MatmulToMmt4DPass> {
public:
  using TritonARM64MatmulToMmt4DBase::TritonARM64MatmulToMmt4DBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect, scf::SCFDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override {
    auto moduleOp = getOperation();
    auto ctx = moduleOp.getContext();

    if (vectorExt == SME) {
      RewritePatternSet f16Patterns(ctx);
      f16Patterns.add<FoldExtFIntoMatmul<MatmulOp>,
                      FoldExtFIntoMatmul<BatchMatmulOp>, WidenF16Accumulator>(
          ctx);
      if (failed(applyPatternsGreedily(moduleOp, std::move(f16Patterns))))
        return signalPassFailure();

      // After the f16 inputs are folded into the batch_matmul.
      RewritePatternSet batchPatterns(ctx);
      batchPatterns.add<UnrollBatchMatmul>(ctx);
      if (failed(applyPatternsGreedily(moduleOp, std::move(batchPatterns))))
        return signalPassFailure();
    }

    RewritePatternSet patterns(ctx);

    ControlBlockPackMatmulFn controlFn =
        [&](linalg::LinalgOp op) -> BlockPackMatmulOptions {
      BlockPackMatmulOptions options;
      // TODO: figure out optimal block sizes
      options.blockFactors = SmallVector<int64_t>{32, 32, 1};
      return options;
    };

    linalg::populateBlockPackMatmulPatterns(patterns, controlFn);
    patterns.add<SpecializeGenericOpPattern>(ctx);
    linalg::populateFoldAddIntoDestPatterns(patterns);
    if (failed(applyPatternsGreedily(getOperation(),
                                     std::move(patterns)))) {
      return signalPassFailure();
    }

    // Hoist the matched pack/unpack pairs of loop-carried accumulators before
    // lowering them: the hoisting looks for linalg.pack/linalg.unpack ops, which
    // the lowering below turns into reshapes and transposes.
    hoistPackedAccumulators(getOperation());

    RewritePatternSet lowerPatterns(ctx);
    lowerPatterns.add<LowerPackPattern>(ctx);
    lowerPatterns.add<LowerUnPackPattern>(ctx);
    if (failed(applyPatternsGreedily(getOperation(),
                                     std::move(lowerPatterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
triton::createTritonARM64MatmulToMmt4DPass(
    const TritonARM64MatmulToMmt4DOptions &options) {
  return std::make_unique<TritonARM64MatmulToMmt4DPass>(options);
}
