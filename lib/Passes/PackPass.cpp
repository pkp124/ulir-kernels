//===----------------------------------------------------------------------===//
// KSPackPass — Pack B operand of linalg.matmul for cache-efficient access
//
// Milestone: M4 (RISC-V RVV Target)
// Design: DES-009 (docs/design/DES-009-m4-rvv-lowering.md)
//
// Packing strategy:
//   Before packing, B has layout [K, N] — accessing N-columns of B in the
//   inner loop causes strided reads with poor cache utilization.
//
//   After packing, B has layout [N/NR, K, NR] — the NR inner columns are
//   contiguous in memory, enabling stride-free vector loads in the
//   micro-kernel.
//
//   linalg.matmul ins(%A[M,K], %B[K,N]) outs(%C[M,N])
//   ──►
//   %Bp = linalg.pack %B inner_dims_pos=[1] inner_tiles=[NR]
//           : tensor<KxNxf32> -> tensor<Nx/NRxKxNRxf32>
//   scf.for %p = 0 to N/NR
//     linalg.matmul ins(%A, %Bp[%p]) outs(%C[:, %p * NR : (%p + 1) * NR])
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
#include "mlir/IR/PatternMatch.h"

namespace kernelsmith {

#define GEN_PASS_DEF_KSPACKPASS
#include "KernelSmith/Passes/Passes.h.inc"

using namespace mlir;

//===----------------------------------------------------------------------===//
// Packing pattern
//===----------------------------------------------------------------------===//

/// Pack linalg.matmul B operand into column-panel layout.
///
/// The packed layout for B is [N/NR, K, NR]:
///   - Outer dim 0: N panels of width NR
///   - Dim 1: K reduction axis
///   - Inner dim 2: NR contiguous elements (stride-free load)
///
/// This matches the GEBP (General-to-Blocked Panel) micro-kernel layout
/// used by high-performance BLAS implementations (BLIS, OpenBLAS, etc.).
///
/// Packs B if the shapes are static and N holds at least one panel. Otherwise
/// leaves `matmul` as it is. This includes matmuls with their own indexing
/// maps, such as a transposed B, because the packed layout assumes B is [K, N].
static void packMatmulB(IRRewriter &rewriter, linalg::MatmulOp matmul,
                        int64_t packFactor) {
  if (matmul.hasUserDefinedMaps())
    return;

  Value A = matmul.getOperand(0); // [M, K]
  Value B = matmul.getOperand(1); // [K, N]
  Value C = matmul.getOperand(2); // [M, N] output/init

  auto bType = dyn_cast<RankedTensorType>(B.getType());
  auto cType = dyn_cast<RankedTensorType>(C.getType());
  if (!bType || !cType)
    return;

  // Only handle static shapes for now.
  if (!bType.hasStaticShape() || !cType.hasStaticShape())
    return;

  int64_t K = bType.getDimSize(0);
  int64_t N = bType.getDimSize(1);

  // Columns that do not fill a panel stay unpacked. Split them off first, and
  // pack the part that remains divisible.
  if (N < packFactor || K == 0 || cType.getDimSize(0) == 0)
    return;
  if (N % packFactor != 0) {
    rewriter.setInsertionPoint(matmul);
    auto [main, remainder] = linalg::splitOp(
        rewriter, cast<TilingInterface>(matmul.getOperation()),
        /*dimension=*/1, rewriter.getIndexAttr(N - N % packFactor));
    matmul = cast<linalg::MatmulOp>(main.getOperation());
    A = matmul.getOperand(0);
    B = matmul.getOperand(1);
    C = matmul.getOperand(2);
    bType = cast<RankedTensorType>(B.getType());
    cType = cast<RankedTensorType>(C.getType());
    N = bType.getDimSize(1);
    (void)remainder;
  }

  Location loc = matmul.getLoc();
  rewriter.setInsertionPoint(matmul);

  int64_t numPanels = N / packFactor;

  // === Pack B: [K, N] -> [numPanels, K, NR] ===
  // inner_dims_pos=[1] means we tile dim-1 (N) with tiles of size NR.
  auto packedBType =
      RankedTensorType::get({numPanels, K, packFactor}, bType.getElementType());
  SmallVector<OpFoldResult> innerTiles{rewriter.getIndexAttr(packFactor)};
  SmallVector<int64_t> outerDimsPerm{1, 0};
  Value packedBInit = rewriter.create<tensor::EmptyOp>(
      loc, packedBType.getShape(), packedBType.getElementType());
  auto packB =
      rewriter.create<linalg::PackOp>(loc, B, packedBInit,
                                      /*innerDimsPos=*/ArrayRef<int64_t>{1},
                                      /*innerTiles=*/innerTiles,
                                      /*paddingValue=*/std::optional<Value>{},
                                      /*outerDimsPerm=*/outerDimsPerm);

  // === One ordinary matmul for each panel ===
  //
  //   for panel in [0, numPanels):
  //     C[:, panel * NR : (panel + 1) * NR] += A * packedB[panel]
  //
  // Keeping linalg.matmul lets --ks-tile and --ks-vectorize treat packed and
  // unpacked kernels alike.
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  Value panels = rewriter.create<arith::ConstantIndexOp>(loc, numPanels);
  auto loop = rewriter.create<scf::ForOp>(
      loc, zero, panels, one, ValueRange{C},
      [&](OpBuilder &b, Location loc, Value panel, ValueRange iterArgs) {
        OpFoldResult i0 = b.getIndexAttr(0), i1 = b.getIndexAttr(1);
        OpFoldResult rows = b.getIndexAttr(cType.getDimSize(0));
        OpFoldResult depth = b.getIndexAttr(K);
        OpFoldResult width = b.getIndexAttr(packFactor);

        auto panelType =
            RankedTensorType::get({K, packFactor}, bType.getElementType());
        Value bPanel = b.create<tensor::ExtractSliceOp>(
            loc, panelType, packB.getResult(),
            SmallVector<OpFoldResult>{panel, i0, i0},
            SmallVector<OpFoldResult>{i1, depth, width},
            SmallVector<OpFoldResult>{i1, i1, i1});

        Value column = b.create<affine::AffineApplyOp>(
            loc, b.getAffineDimExpr(0) * packFactor, panel);
        SmallVector<OpFoldResult> offsets{i0, column};
        SmallVector<OpFoldResult> sizes{rows, width};
        SmallVector<OpFoldResult> strides{i1, i1};
        Value cPanel = b.create<tensor::ExtractSliceOp>(
            loc, iterArgs[0], offsets, sizes, strides);
        // Clone, so that attributes such as an unsigned cast are kept.
        Value product = clone(b, matmul.getOperation(), cPanel.getType(),
                              ValueRange{A, bPanel, cPanel})
                            ->getResult(0);
        Value updated = b.create<tensor::InsertSliceOp>(
            loc, product, iterArgs[0], offsets, sizes, strides);
        b.create<scf::YieldOp>(loc, updated);
      });

  rewriter.replaceOp(matmul, loop.getResults());
}

//===----------------------------------------------------------------------===//
// Pass implementation
//===----------------------------------------------------------------------===//

struct KSPackPass : impl::KSPackPassBase<KSPackPass> {
  using KSPackPassBase::KSPackPassBase;

  void runOnOperation() override {
    int64_t factor = packFactor.getValue();
    if (factor == 0)
      return; // no-op

    // Pack the matmuls that exist now, and not the ones created for the panels.
    SmallVector<linalg::MatmulOp> matmulOps;
    getOperation().walk([&](linalg::MatmulOp op) { matmulOps.push_back(op); });

    IRRewriter rewriter(&getContext());
    for (linalg::MatmulOp matmul : matmulOps)
      packMatmulB(rewriter, matmul, factor);
  }
};

} // namespace kernelsmith
