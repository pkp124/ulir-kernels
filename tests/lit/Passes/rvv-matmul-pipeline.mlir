// The passes and options of scripts/compile-rvv.sh, on a matmul whose sizes are
// not multiples of any tile size.

// RUN: %ks-opt %s \
// RUN:   --ks-lower-to-linalg \
// RUN:   "--ks-tile=tile-size-m=128 tile-size-n=128 tile-size-k=256" \
// RUN:   --ks-pack=pack-factor=32 \
// RUN:   "--ks-tile=tile-size-m=16 tile-size-n=32 tile-size-k=1" \
// RUN:   --ks-vectorize=require-vectorized=true -o %t.vector
// RUN: %FileCheck %s --check-prefix=VECTOR < %t.vector
// RUN: %ks-opt %t.vector --ks-lower-to-rvv -o %t.llvm
// RUN: %FileCheck %s --check-prefix=LLVM < %t.llvm
// RUN: %mlir-translate --mlir-to-llvmir %t.llvm -o /dev/null

// B is packed, and every matmul became a contraction of fixed size. The last
// one holds the remaining 4 rows and 20 columns.
// VECTOR-LABEL: func.func @matmul
// VECTOR-NOT:   linalg.matmul
// VECTOR-NOT:   tensor<?
// VECTOR:       linalg.pack
// VECTOR:       vector.contract{{.*}}vector<16x1xf32>, vector<1x32xf32> into vector<16x32xf32>
// VECTOR:       vector.contract{{.*}}vector<4x1xf32>, vector<1x20xf32> into vector<4x20xf32>
// VECTOR-NOT:   linalg.matmul

// Rows of C are updated with vector multiply-adds. Nothing needs MLIR's own
// runtime library.
// LLVM-NOT:     memrefCopy
// LLVM-LABEL:   llvm.func @matmul
// LLVM:         llvm.intr.fmuladd{{.*}}vector<32xf32>
// LLVM:         llvm.intr.fmuladd{{.*}}vector<20xf32>
func.func @matmul(%A: tensor<20x24xf32>, %B: tensor<24x52xf32>)
    -> tensor<20x52xf32> {
  %C = ks.matmul %A, %B : tensor<20x24xf32>, tensor<24x52xf32>
      -> tensor<20x52xf32>
  return %C : tensor<20x52xf32>
}
