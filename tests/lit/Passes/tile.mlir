// Tests for --ks-tile: tile linalg.matmul into scf.for loops.
//
// RUN: %ks-opt %s --ks-lower-to-linalg \
// RUN:   "--ks-tile=tile-size-m=4 tile-size-n=4 tile-size-k=8" \
// RUN:   | %FileCheck %s
//
// RUN: %ks-opt %s --ks-lower-to-linalg --ks-tile \
// RUN:   | %FileCheck %s --check-prefix=DEFAULT

// ============================================================
// Basic tiling: 3 nested scf.for loops produced
// ============================================================

// CHECK-LABEL:   func @test_basic_tile
// CHECK-NOT:     ks.matmul
// CHECK:         linalg.fill
// CHECK:         scf.for
// CHECK:         scf.for
// CHECK:         scf.for
// CHECK:         tensor.extract_slice
// CHECK:         linalg.matmul
// CHECK:         tensor.insert_slice

// DEFAULT-LABEL: func @test_basic_tile
// DEFAULT-NOT:   ks.matmul
// DEFAULT:       linalg.matmul
func.func @test_basic_tile(%A: tensor<16x32xf32>,
                            %B: tensor<32x16xf32>) -> tensor<16x16xf32> {
  %C = ks.matmul %A, %B : tensor<16x32xf32>, tensor<32x16xf32>
                         -> tensor<16x16xf32>
  return %C : tensor<16x16xf32>
}

// ============================================================
// Rectangular matmul: M != N != K
// ============================================================

// CHECK-LABEL:   func @test_rect_tile
// CHECK-NOT:     ks.matmul
// CHECK:         scf.for
// CHECK:         scf.for
// CHECK:         scf.for
// CHECK:         linalg.matmul

// DEFAULT-LABEL: func @test_rect_tile
// DEFAULT-NOT:   ks.matmul
// DEFAULT:       scf.for
// DEFAULT:       linalg.matmul
func.func @test_rect_tile(%A: tensor<64x128xf32>,
                           %B: tensor<128x32xf32>) -> tensor<64x32xf32> {
  %C = ks.matmul %A, %B : tensor<64x128xf32>, tensor<128x32xf32>
                         -> tensor<64x32xf32>
  return %C : tensor<64x32xf32>
}

// ============================================================
// Two chained matmuls: both should be tiled
// ============================================================

// CHECK-LABEL:   func @test_two_matmuls
// CHECK-NOT:     ks.matmul
// CHECK-COUNT-2: linalg.fill
// CHECK:         scf.for

// DEFAULT-LABEL: func @test_two_matmuls
// DEFAULT-NOT:   ks.matmul
// DEFAULT-COUNT-2: linalg.matmul
func.func @test_two_matmuls(%A: tensor<16x32xf32>,
                             %B: tensor<32x16xf32>,
                             %D: tensor<16x8xf32>) -> tensor<16x8xf32> {
  %C = ks.matmul %A, %B : tensor<16x32xf32>, tensor<32x16xf32>
                         -> tensor<16x16xf32>
  %E = ks.matmul %C, %D : tensor<16x16xf32>, tensor<16x8xf32>
                         -> tensor<16x8xf32>
  return %E : tensor<16x8xf32>
}

// ============================================================
// f16 element type: tiling is type-agnostic
// ============================================================

// CHECK-LABEL:   func @test_f16_tile
// CHECK-NOT:     ks.matmul
// CHECK:         linalg.fill
// CHECK:         scf.for
// CHECK:         linalg.matmul

// DEFAULT-LABEL: func @test_f16_tile
// DEFAULT-NOT:   ks.matmul
// DEFAULT:       linalg.matmul
func.func @test_f16_tile(%A: tensor<16x32xf16>,
                          %B: tensor<32x16xf16>) -> tensor<16x16xf16> {
  %C = ks.matmul %A, %B : tensor<16x32xf16>, tensor<32x16xf16>
                         -> tensor<16x16xf16>
  return %C : tensor<16x16xf16>
}

// ============================================================
// Partial tiles are split off, so that every tile has a fixed size
// ============================================================

// CHECK-LABEL:   func @test_partial_tiles
// CHECK-NOT:     tensor<?
// CHECK:         linalg.matmul
// CHECK-SAME:    tensor<4x8xf32>, tensor<8x4xf32>
// CHECK:         linalg.matmul
// CHECK-SAME:    tensor<4x8xf32>, tensor<8x1xf32>
// CHECK:         linalg.matmul
// CHECK-SAME:    tensor<2x8xf32>, tensor<8x4xf32>
// CHECK:         linalg.matmul
// CHECK-SAME:    tensor<2x8xf32>, tensor<8x1xf32>
// CHECK-NOT:     linalg.matmul
// CHECK:         return

// A matmul that fits into one tile gets no loops.
// DEFAULT-LABEL: func @test_partial_tiles
// DEFAULT-NOT:   scf.for
// DEFAULT:       linalg.matmul
func.func @test_partial_tiles(%A: tensor<6x8xf32>,
                              %B: tensor<8x5xf32>) -> tensor<6x5xf32> {
  %C = ks.matmul %A, %B : tensor<6x8xf32>, tensor<8x5xf32> -> tensor<6x5xf32>
  return %C : tensor<6x5xf32>
}

// A matmul over an empty dimension leaves C as it is.
// CHECK-LABEL:   func @test_empty_reduction
// CHECK-NOT:     linalg.matmul
// CHECK:         return %arg2
func.func @test_empty_reduction(%A: tensor<6x0xf32>, %B: tensor<0x5xf32>,
                                %C: tensor<6x5xf32>) -> tensor<6x5xf32> {
  %D = linalg.matmul ins(%A, %B : tensor<6x0xf32>, tensor<0x5xf32>)
                     outs(%C : tensor<6x5xf32>) -> tensor<6x5xf32>
  return %D : tensor<6x5xf32>
}

// CHECK-LABEL:   func @test_empty_rows
// CHECK-NOT:     linalg.matmul
// CHECK:         return %arg2
func.func @test_empty_rows(%A: tensor<0x4xf32>, %B: tensor<4x5xf32>,
                           %C: tensor<0x5xf32>) -> tensor<0x5xf32> {
  %D = linalg.matmul ins(%A, %B : tensor<0x4xf32>, tensor<4x5xf32>)
                     outs(%C : tensor<0x5xf32>) -> tensor<0x5xf32>
  return %D : tensor<0x5xf32>
}
