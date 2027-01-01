// RUN: %ks-opt %s --ks-pack | %FileCheck %s
// RUN: %ks-opt %s "--ks-pack=pack-factor=0" | %FileCheck %s --check-prefix=NOOP

// ============================================================
// Basic B packing: [K, N] -> [N/NR, K, NR]
// N=128 divisible by pack-factor=32 (default).
// ============================================================

// CHECK-LABEL: func @test_pack_matmul
// CHECK:       %[[PACK:.*]] = linalg.pack
// CHECK:       scf.for %[[PANEL:.*]] = %{{.*}} to %{{.*}} step
// CHECK:         %[[B:.*]] = tensor.extract_slice %[[PACK]][%[[PANEL]], 0, 0] [1, 256, 32]
// CHECK-SAME:      to tensor<256x32xf32>
// CHECK:         linalg.matmul ins(%{{.*}}, %[[B]]
// CHECK-NOT:   linalg.unpack
// CHECK:       return
func.func @test_pack_matmul(
    %A: tensor<64x256xf32>,
    %B: tensor<256x128xf32>,
    %C: tensor<64x128xf32>) -> tensor<64x128xf32> {
  %D = linalg.matmul ins(%A, %B : tensor<64x256xf32>, tensor<256x128xf32>)
                     outs(%C : tensor<64x128xf32>) -> tensor<64x128xf32>
  return %D : tensor<64x128xf32>
}

// ============================================================
// Verify linalg.pack output shape: [N/NR, K, NR] = [4, 256, 32]
// ============================================================

// CHECK-LABEL: func @test_pack_shape
// CHECK:       linalg.pack
// CHECK-SAME:  inner_dims_pos = [1]
// CHECK-SAME:  inner_tiles = [32]
// CHECK-SAME:  tensor<256x128xf32> -> tensor<4x256x32xf32>
func.func @test_pack_shape(
    %A: tensor<32x256xf32>,
    %B: tensor<256x128xf32>,
    %C: tensor<32x128xf32>) -> tensor<32x128xf32> {
  %D = linalg.matmul ins(%A, %B : tensor<32x256xf32>, tensor<256x128xf32>)
                     outs(%C : tensor<32x128xf32>) -> tensor<32x128xf32>
  return %D : tensor<32x128xf32>
}

// ============================================================
// pack-factor=0 must be a no-op (linalg.matmul unchanged)
// ============================================================

// NOOP-LABEL: func @test_pack_noop
// NOOP:       linalg.matmul
// NOOP-NOT:   linalg.pack
func.func @test_pack_noop(
    %A: tensor<64x256xf32>,
    %B: tensor<256x128xf32>,
    %C: tensor<64x128xf32>) -> tensor<64x128xf32> {
  %D = linalg.matmul ins(%A, %B : tensor<64x256xf32>, tensor<256x128xf32>)
                     outs(%C : tensor<64x128xf32>) -> tensor<64x128xf32>
  return %D : tensor<64x128xf32>
}

// ============================================================
// Custom pack factor = 8 (for VLEN=256/LMUL=1/f32)
// ============================================================

// RUN: %ks-opt %s "--ks-pack=pack-factor=8" | %FileCheck %s --check-prefix=NR8

// NR8-LABEL: func @test_pack_nr8
// NR8:       linalg.pack
// NR8-SAME:  inner_tiles = [8]
// NR8-SAME:  tensor<256x64xf32> -> tensor<8x256x8xf32>
func.func @test_pack_nr8(
    %A: tensor<32x256xf32>,
    %B: tensor<256x64xf32>,
    %C: tensor<32x64xf32>) -> tensor<32x64xf32> {
  %D = linalg.matmul ins(%A, %B : tensor<32x256xf32>, tensor<256x64xf32>)
                     outs(%C : tensor<32x64xf32>) -> tensor<32x64xf32>
  return %D : tensor<32x64xf32>
}

// ============================================================
// Columns that do not fill a panel stay unpacked
// ============================================================

// CHECK-LABEL: func @test_pack_partial_panel
// CHECK:       linalg.pack
// CHECK-SAME:  tensor<16x32xf32> -> tensor<1x16x32xf32>
// CHECK:       linalg.matmul
// CHECK-SAME:  tensor<8x16xf32>, tensor<16x32xf32>
// CHECK:       linalg.matmul
// CHECK-SAME:  tensor<8x16xf32>, tensor<16x1xf32>
func.func @test_pack_partial_panel(
    %A: tensor<8x16xf32>,
    %B: tensor<16x33xf32>,
    %C: tensor<8x33xf32>) -> tensor<8x33xf32> {
  %D = linalg.matmul ins(%A, %B : tensor<8x16xf32>, tensor<16x33xf32>)
                     outs(%C : tensor<8x33xf32>) -> tensor<8x33xf32>
  return %D : tensor<8x33xf32>
}

// CHECK-LABEL: func @test_pack_less_than_a_panel
// CHECK-NOT:   linalg.pack
// CHECK:       linalg.matmul
func.func @test_pack_less_than_a_panel(
    %A: tensor<8x16xf32>,
    %B: tensor<16x31xf32>,
    %C: tensor<8x31xf32>) -> tensor<8x31xf32> {
  %D = linalg.matmul ins(%A, %B : tensor<8x16xf32>, tensor<16x31xf32>)
                     outs(%C : tensor<8x31xf32>) -> tensor<8x31xf32>
  return %D : tensor<8x31xf32>
}

// ============================================================
// Attributes of the matmul are kept
// ============================================================

#a = affine_map<(m, n, k) -> (m, k)>
#b_transposed = affine_map<(m, n, k) -> (n, k)>
#c = affine_map<(m, n, k) -> (m, n)>

// The packed layout assumes that B is [K, N].
// CHECK-LABEL: func @test_transposed_b_is_not_packed
// CHECK-NOT:   linalg.pack
// CHECK:       linalg.matmul indexing_maps
func.func @test_transposed_b_is_not_packed(
    %A: tensor<32x32xf32>,
    %B: tensor<32x32xf32>,
    %C: tensor<32x32xf32>) -> tensor<32x32xf32> {
  %D = linalg.matmul indexing_maps = [#a, #b_transposed, #c]
                     ins(%A, %B : tensor<32x32xf32>, tensor<32x32xf32>)
                     outs(%C : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %D : tensor<32x32xf32>
}

// CHECK-LABEL: func @test_unsigned_cast
// CHECK:       linalg.pack
// CHECK:       linalg.matmul {cast = #linalg.type_fn<cast_unsigned>}
func.func @test_unsigned_cast(
    %A: tensor<4x4xi8>,
    %B: tensor<4x32xi8>,
    %C: tensor<4x32xi32>) -> tensor<4x32xi32> {
  %D = linalg.matmul {cast = #linalg.type_fn<cast_unsigned>}
                     ins(%A, %B : tensor<4x4xi8>, tensor<4x32xi8>)
                     outs(%C : tensor<4x32xi32>) -> tensor<4x32xi32>
  return %D : tensor<4x32xi32>
}

// CHECK-LABEL: func @test_empty_reduction
// CHECK-NOT:   linalg.pack
func.func @test_empty_reduction(
    %A: tensor<4x0xf32>,
    %B: tensor<0x32xf32>,
    %C: tensor<4x32xf32>) -> tensor<4x32xf32> {
  %D = linalg.matmul ins(%A, %B : tensor<4x0xf32>, tensor<0x32xf32>)
                     outs(%C : tensor<4x32xf32>) -> tensor<4x32xf32>
  return %D : tensor<4x32xf32>
}
