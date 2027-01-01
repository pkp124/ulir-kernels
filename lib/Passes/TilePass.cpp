//===----------------------------------------------------------------------===//
// KSTilePass — Tile linalg structured ops for cache efficiency
//
// Design: DES-008 (docs/design/DES-008-m3-linalg-matmul-lowering.md)
//
// Tiling rule (example, tile_m=64, tile_n=64, tile_k=256):
//
//   %C = linalg.matmul ins(%A, %B) outs(%zero)
//   ──►
//   %C = scf.for %m = 0 to M step 64 iter_args(%c0 = %zero) {
//     %C1 = scf.for %n = 0 to N step 64 iter_args(%c1 = %c0) {
//       %C2 = scf.for %k = 0 to K step 256 iter_args(%c2 = %c1) {
//         %a_tile = tensor.extract_slice %A[%m,%k][tm,tk][1,1]
//         %b_tile = tensor.extract_slice %B[%k,%n][tk,tn][1,1]
//         %c_tile = tensor.extract_slice %c2[%m,%n][tm,tn][1,1]
//         %c_new  = linalg.matmul ins(%a_tile, %b_tile) outs(%c_tile)
//         %c2_new = tensor.insert_slice %c_new into %c2[%m,%n][tm,tn][1,1]
//         scf.yield %c2_new
//       }
//       scf.yield %C2
//     }
//     scf.yield %C1
//   }
//
// Uses linalg::tileLinalgOp (MLIRLinalgTransforms) with LinalgTilingOptions.
// Tile size = 0 on any dimension means "do not tile that dimension".
// A static size that the tile size does not divide is split into a divisible
// part and a remainder first. Dynamic sizes get an affine.min instead.
//===----------------------------------------------------------------------===//

#include "KernelSmith/Dialect/Kernel/KernelDialect.h"
#include "KernelSmith/Passes/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace kernelsmith {

// Pull in the generated pass base class.
#define GEN_PASS_DEF_KSTILEPASS
#include "KernelSmith/Passes/Passes.h.inc"

using namespace mlir;

//===----------------------------------------------------------------------===//
// Pass implementation
//===----------------------------------------------------------------------===//

/// Tiles `matmul` so that every tile has a static shape wherever the operand
/// shapes are static. Later passes can only pack and vectorize static shapes.
///
/// A static dimension that the tile size does not divide is first split into a
/// part that it does divide and a remainder, and both parts are tiled on their
/// own. A static dimension that fits into one tile gets no loop.
static LogicalResult splitAndTile(IRRewriter &rewriter, linalg::MatmulOp matmul,
                                  ArrayRef<int64_t> tileSizes) {
  SmallVector<int64_t> extents = matmul.getStaticLoopRanges();
  SmallVector<int64_t> effectiveSizes(tileSizes);

  // A matmul over an empty dimension adds nothing to C.
  if (llvm::is_contained(extents, 0)) {
    rewriter.replaceOp(matmul, matmul.hasPureTensorSemantics()
                                   ? ValueRange(matmul.getOutputs())
                                   : ValueRange());
    return success();
  }

  for (auto [dim, extent] : llvm::enumerate(extents)) {
    int64_t size = tileSizes[dim];
    if (size == 0 || ShapedType::isDynamic(extent))
      continue;
    if (extent <= size) {
      effectiveSizes[dim] = 0;
      continue;
    }
    if (extent % size == 0)
      continue;

    rewriter.setInsertionPoint(matmul);
    auto [main, remainder] =
        linalg::splitOp(rewriter, cast<TilingInterface>(matmul.getOperation()),
                        dim, rewriter.getIndexAttr(extent - extent % size));
    if (!main || !remainder)
      return matmul.emitError("failed to split linalg.matmul for tiling");
    auto mainMatmul = cast<linalg::MatmulOp>(main.getOperation());
    auto remainderMatmul = cast<linalg::MatmulOp>(remainder.getOperation());
    if (failed(splitAndTile(rewriter, mainMatmul, tileSizes)))
      return failure();
    return splitAndTile(rewriter, remainderMatmul, tileSizes);
  }

  if (llvm::all_of(effectiveSizes, [](int64_t size) { return size == 0; }))
    return success();

  linalg::LinalgTilingOptions opts;
  opts.setTileSizes(effectiveSizes);
  rewriter.setInsertionPoint(matmul);
  FailureOr<linalg::TiledLinalgOp> result =
      linalg::tileLinalgOp(rewriter, matmul, opts);
  if (failed(result))
    return matmul.emitError("linalg::tileLinalgOp failed on linalg.matmul");
  // tensorResults holds the values yielded by the outermost tiled loop.
  rewriter.replaceOp(matmul, result->tensorResults);
  return success();
}

struct KSTilePass : impl::KSTilePassBase<KSTilePass> {
  using KSTilePassBase::KSTilePassBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    IRRewriter rewriter(func->getContext());

    // Collect all linalg.matmul ops before transforming to avoid
    // invalidating the walk iterator during in-place rewriting.
    SmallVector<linalg::MatmulOp> matmulOps;
    func.walk([&](linalg::MatmulOp op) { matmulOps.push_back(op); });

    if (matmulOps.empty())
      return;

    // A tile size of 0 means "do not tile this dimension". If all three
    // dimensions are 0 the pass is a no-op — bail early.
    if (tileSizeM == 0 && tileSizeN == 0 && tileSizeK == 0)
      return;

    SmallVector<int64_t> tileSizes{tileSizeM, tileSizeN, tileSizeK};
    for (linalg::MatmulOp matmulOp : matmulOps) {
      if (failed(splitAndTile(rewriter, matmulOp, tileSizes))) {
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace kernelsmith
