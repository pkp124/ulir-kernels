//===----------------------------------------------------------------------===//
// KSVectorizePass — Vectorize inner linalg ops to the vector dialect
//
// Milestone: M4 (RISC-V RVV Target)
// Design: DES-009 (docs/design/DES-009-m4-rvv-lowering.md)
//
// This pass applies MLIR's linalg vectorization to the innermost tiled ops.
// It converts linalg.matmul, linalg.generic (from activations),
// and similar structured ops to vector.transfer_read/write + vector.contract
// ops.
//
// The resulting vector dialect IR is target-independent. The --ks-lower-to-rvv
// pass then lowers it to LLVM dialect with RVV semantics (via the RISC-V
// vector backend in LLVM).
//
// Vectorization requirements:
//   - All linalg ops must have fully static shapes (set by --ks-tile).
//   - The inner tile N dimension should be a multiple of VLMAX for the target
//     to enable clean vector register allocation without padding.
//
// Typical pipeline for RVV matmul:
//   --ks-lower-to-linalg                  ks.matmul -> linalg.matmul
//   --ks-tile="tile-size-m=128 ..."       L2 tiling
//   --ks-pack                             pack B, one linalg.matmul per panel
//   --ks-tile="tile-size-m=16 ..."        register tiling
//   --ks-vectorize                        linalg.* -> vector.*
//   --ks-lower-to-rvv                     vector.* -> llvm.* (RVV)
//===----------------------------------------------------------------------===//

#include "KernelSmith/Dialect/Kernel/KernelDialect.h"
#include "KernelSmith/Passes/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace kernelsmith {

#define GEN_PASS_DEF_KSVECTORIZEPASS
#include "KernelSmith/Passes/Passes.h.inc"

using namespace mlir;

//===----------------------------------------------------------------------===//
// Pass implementation
//===----------------------------------------------------------------------===//

/// Vectorizes a matmul of static shape into one vector.contract. MLIR's own
/// vectorizer broadcasts A and B over all three loops instead, which later
/// becomes one multiply-add for each element.
static LogicalResult vectorizeMatmul(IRRewriter &rewriter,
                                     linalg::MatmulOp matmul) {
  if (matmul.hasUserDefinedMaps() || !matmul.hasPureTensorSemantics())
    return failure();
  Value lhs = matmul.getOperand(0);
  Value rhs = matmul.getOperand(1);
  Value acc = matmul.getOperand(2);
  Type elementType = getElementTypeOrSelf(acc);
  for (Value operand : {lhs, rhs, acc}) {
    auto type = cast<RankedTensorType>(operand.getType());
    if (!type.hasStaticShape() || type.getElementType() != elementType ||
        llvm::is_contained(type.getShape(), 0))
      return failure();
  }

  Location loc = matmul.getLoc();
  rewriter.setInsertionPoint(matmul);
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value padding = rewriter.create<arith::ConstantOp>(
      loc, rewriter.getZeroAttr(elementType));
  SmallVector<bool> inBounds(2, true);
  auto read = [&](Value tensor) -> Value {
    auto type = cast<RankedTensorType>(tensor.getType());
    return rewriter.create<vector::TransferReadOp>(
        loc, VectorType::get(type.getShape(), elementType), tensor,
        ValueRange{zero, zero}, padding, ArrayRef<bool>(inBounds));
  };

  Value a = read(lhs), b = read(rhs), c = read(acc);
  AffineExpr m, n, k;
  bindDims(rewriter.getContext(), m, n, k);
  Value contract = rewriter.create<vector::ContractionOp>(
      loc, a, b, c, ArrayRef<ArrayRef<AffineExpr>>{{m, k}, {k, n}, {m, n}},
      ArrayRef<vector::IteratorType>{vector::IteratorType::parallel,
                                     vector::IteratorType::parallel,
                                     vector::IteratorType::reduction});
  rewriter.replaceOpWithNewOp<vector::TransferWriteOp>(
      matmul, contract, acc, ValueRange{zero, zero}, ArrayRef<bool>(inBounds));
  return success();
}

struct KSVectorizePass : impl::KSVectorizePassBase<KSVectorizePass> {
  using KSVectorizePassBase::KSVectorizePassBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    IRRewriter rewriter(func->getContext());

    // Collect all linalg ops that are vectorizable.
    // We collect before transforming to avoid iterator invalidation.
    SmallVector<linalg::LinalgOp> linalgOps;
    func.walk([&](linalg::LinalgOp op) {
      // Skip ops that are not at the innermost level (i.e., those that still
      // have tiling loops around them will be inside scf.for — they are fine).
      // The vectorizer handles them in place.
      linalgOps.push_back(op);
    });

    if (linalgOps.empty())
      return;

    // Apply linalg vectorization to each op.
    // linalg::vectorize rewrites the op into vector.contract + transfer ops.
    // It requires:
    //   - Static shapes on all dimensions.
    //   - No indexing maps with unsupported patterns.
    for (linalg::LinalgOp linalgOp : linalgOps) {
      // Skip pack/unpack ops — they are not directly vectorizable.
      if (isa<linalg::PackOp, linalg::UnPackOp>(linalgOp.getOperation()))
        continue;

      // An operation over an empty dimension does nothing, and there are no
      // vectors of size 0.
      if (llvm::is_contained(linalgOp.getStaticLoopRanges(), 0))
        continue;

      rewriter.setInsertionPoint(linalgOp);

      if (auto matmul = dyn_cast<linalg::MatmulOp>(linalgOp.getOperation()))
        if (succeeded(vectorizeMatmul(rewriter, matmul)))
          continue;

      // linalg::vectorize returns replacement values for tensor results; use
      // them to remove the original linalg op from the tensor SSA chain.
      FailureOr<linalg::VectorizationResult> result = linalg::vectorize(
          rewriter, linalgOp, /*inputVectorSizes=*/{},
          /*inputScalableVecDims=*/{}, /*vectorizeNDExtract=*/false,
          /*flatten1DDepthwiseConv=*/false);
      if (failed(result)) {
        // Non-fatal: some ops (e.g. dynamic-shape linalg.generic from partial
        // tiles) cannot be vectorized. Emit a remark and continue.
        if (requireVectorized) {
          linalgOp.emitError("ks-vectorize: cannot vectorize this operation");
          signalPassFailure();
          return;
        }
        linalgOp.emitRemark("ks-vectorize: skipping non-vectorizable op");
        continue;
      }

      if (linalgOp->getNumResults() == 0)
        rewriter.eraseOp(linalgOp);
      else
        rewriter.replaceOp(linalgOp, result->replacements);
    }
  }
};

} // namespace kernelsmith
