# DES-009: Milestone 4 — RISC-V RVV Lowering Pipeline

| Field    | Value |
|----------|-------|
| ID       | DES-009 |
| Status   | Draft |
| Date     | 2026-03-16 |
| Authors  | KernelSmith team |
| Related  | DES-001, DES-008, ROADMAP.md §Milestone 4 |

## Overview

This document describes the lowering pipeline for Milestone 4: generating
optimized matrix multiplication code for RISC-V vector extension (RVV) targets
from KernelSmith's MLIR dialect representation.

The pipeline transforms `ks.matmul` all the way to LLVM IR that, when compiled
with `llc -march=riscv64 -mattr=+v`, emits RVV instructions
(`vle32.v`, `vfmadd.vv` or `vfmacc.vv`, `vse32.v`, etc.).

---

## 1. Motivation

Milestone 3 (DES-008) established the generic target path:
```
ks.matmul → linalg.matmul → tiled scf.for → (handwritten C)
```

For RISC-V edge SoCs (T-Head C908/C910, SiFive X280, Kendryte K230), a
hand-written or LLVM-autovectorized scalar loop leaves significant performance
on the table. RVV's variable-length vector registers (VLEN=128–16384 bits)
require:

1. **Tiling** to match register tile to VLMAX (elements per vector group).
2. **B-matrix packing** to eliminate strided memory accesses in the inner loop.
3. **Explicit vectorization** to produce vector transfer/arithmetic/reduction
   ops that the RISC-V backend can lower to RVV instructions.
4. **Full lowering to LLVM dialect** so that `mlir-translate` + `llc` can
   target `riscv64` with V extension features.

---

## 2. Target Profile

`target/riscv_rvv_256.h` defines the tile constants for VLEN=256, f32, LMUL=4:

| Parameter      | Value | Formula |
|---------------|-------|---------|
| VLEN           | 256   | hardware baseline |
| SEW            | 32    | f32 element width |
| LMUL           | 4     | register grouping (compute-bound) |
| VLMAX          | 32    | `VLEN * LMUL / SEW = 256*4/32` |
| L2 tile M      | 128   | fits A-panel + C-tile in 512KB L2 |
| L2 tile N      | 128   | |
| L2 tile K      | 256   | |
| Register MR    | 16    | micro-kernel rows |
| Register NR    | 32    | micro-kernel cols = VLMAX |
| Pack factor    | 32    | = NR (column panel width) |

---

## 3. Pass Pipeline

### 3.1 Full Pipeline Invocation

```bash
ks-opt input.mlir \
  --ks-lower-to-linalg \
  "--ks-tile=tile-size-m=128 tile-size-n=128 tile-size-k=256" \
  "--ks-pack=pack-factor=32" \
  "--ks-tile=tile-size-m=16 tile-size-n=32 tile-size-k=1" \
  --ks-vectorize=require-vectorized=true \
  --ks-lower-to-rvv \
  -o lowered.mlir
```

Or use the driver script:
```bash
scripts/compile-rvv.sh kernel.mlir kernel.o
```

### 3.2 Stage-by-Stage Transformations

#### Stage 1: `--ks-lower-to-linalg` (from M3)
```
ks.matmul %A[M,K], %B[K,N] → linalg.fill(0) + linalg.matmul
```

#### Stage 2: `--ks-tile` (L2 tile, from M3)
Tile `linalg.matmul` into L2-sized `scf.for` loops:
```
scf.for %m = 0 to M step 128 {
  scf.for %n = 0 to N step 128 {
    scf.for %k = 0 to K step 256 {
      linalg.matmul  ins(%A_tile[128,256], %B_tile[256,128]) outs(%C_tile[128,128])
    }
  }
}
```

A static size that the tile size does not divide is split first, for example
130 rows into 128 and 2. Both parts are tiled on their own, and a part that fits
into one tile gets no loop. So every tile has a fixed size, which packing and
vectorizing need. This costs code size: the script's two tilings can leave
several copies of the kernel for one matmul.

#### Stage 3: `--ks-pack` (NEW in M4)
Pack the B operand into column-panel layout `[N/NR, K, NR]`:
```
%Bp = linalg.pack %B inner_dims_pos=[1] inner_tiles=[32]
        : tensor<256x128xf32> → tensor<4x256x32xf32>
scf.for %p = 0 to 4 {
  linalg.matmul ins(%A, %Bp[%p]) outs(%C[:, 32 * %p : 32 * %p + 32])
}
```

**Why pack B?** In the unpacked layout, column access in the inner loop strides
by `N * sizeof(f32)` — cache-unfriendly for large N. Packing reorders B into
`NR`-wide panels so the inner loop's vector loads are unit-stride.

Each panel gets an ordinary `linalg.matmul`, so the next stages treat packed and
unpacked kernels alike.

#### Stage 4: `--ks-tile` (register tile)
Tile the matmul of each panel to the micro-kernel, one step of K at a time:
```
scf.for %m = 0 to 128 step 16 {
  scf.for %k = 0 to 256 step 1 {
    linalg.matmul ins(%A_tile[16,1], %Bp_tile[1,32]) outs(%C_tile[16,32])
  }
}
```

#### Stage 5: `--ks-vectorize` (NEW in M4)
Each `linalg.matmul` of fixed size becomes one contraction:
```
%a = vector.transfer_read %A_tile  : tensor<16x1xf32>, vector<16x1xf32>
%b = vector.transfer_read %Bp_tile : tensor<1x32xf32>, vector<1x32xf32>
%c = vector.transfer_read %C_tile  : tensor<16x32xf32>, vector<16x32xf32>
%d = vector.contract {indexing_maps=...} %a, %b, %c : ... into vector<16x32xf32>
vector.transfer_write %d, %C_tile
```

The pass creates the contraction itself. MLIR 21's vectorizer would broadcast A
and B over all three loops, which ends in one multiply-add for each element. It
still handles all other operations. With `require-vectorized`, an operation that
can't be vectorized is an error instead of a scalar loop.

#### Current integration note
`scripts/compile-rvv.sh` runs all of these stages. CI compiles
`tests/riscv/generated_matmul.mlir` with it and runs the result on QEMU. The
packed copy of B is allocated with `malloc`, unless
`--ks-materialize-pack-workspace` (DES-010) places it in the caller's workspace.
The script doesn't run that pass.

#### Stage 6: `--ks-lower-to-rvv` (NEW in M4)
Full lowering from vector/tensor/scf to LLVM dialect via a nested PassManager:

| Sub-stage | Conversion |
|-----------|-----------|
| lower packs | `linalg.pack` → reshape and transpose, because bufferization doesn't support it |
| one-shot-bufferize | tensor → memref (function-boundary buffers) |
| copies to loops | `memref.copy` → `linalg.generic`, so that no call to MLIR's runtime library is left |
| convert-linalg-to-loops | remaining `linalg.generic` → `scf.for` |
| vector preparation | `vector.contract` → `vector.fma` for each row; bounded `vector.multi_reduction` and multidimensional transfers → LLVM-ready vector/SCF ops |
| expand-strided-metadata | tiled `memref.subview` → explicit metadata and affine operations |
| lower-affine | `affine.apply` → `arith` |
| convert-scf-to-cf | `scf.for/if` → `cf.br` (flat CFG) |
| convert-vector-to-llvm | `vector.*` → `llvm.*` with SIMD semantics |
| convert-math/ub-to-llvm | normalization math and vector poison padding → `llvm.*` |
| finalize-memref-to-llvm | `memref.*` → `llvm.*` (GEPs) |
| convert-arith-to-llvm | `arith.*` → `llvm.*` |
| convert-func-to-llvm | `func.func` → `llvm.func` |
| reconcile-unrealized-casts | clean up cast chains |

Vector multi-reduction preparation is bounded to 512 result elements, matching
the `16x32` RVV register tile. Larger untiled reductions are rejected with a
diagnostic instead of leaving partially converted vector operations in the
output. After this stage, the pass verifies that only LLVM operations remain,
and `mlir-translate --mlir-to-llvmir` produces LLVM IR.

#### Stage 7: `llc` (external)
```bash
llc -march=riscv64 -mattr=+m,+a,+c,+v,+zve64d,+zvl256b \
    -float-abi=hard -filetype=obj module.ll -o module.o
```

The LLVM RISC-V backend emits:
- `vle32.v` for unit-stride vector loads (from `vector.transfer_read`)
- `vfmadd.vv` or `vfmacc.vv` for matmul: one element of A, repeated, times a row
  of B. The `.vf` forms would avoid the repeated element (#89).
- `vse32.v` for vector stores (from `vector.transfer_write`)
- `vsetvli` is inserted by the backend, minimized across loop bodies

---

## 4. B-Matrix Packing Design

### 4.1 Layout Transformation

```
Before packing — B[K, N] (row-major):
  B[0][0]  B[0][1]  ... B[0][NR-1]  B[0][NR]  ...
  B[1][0]  B[1][1]  ... B[1][NR-1]  B[1][NR]  ...
  ...
  B[K-1][0] ...

After packing — Bp[N/NR, K, NR] (panel-major):
  Panel 0: B[0..K-1][0..NR-1]   (all K rows of first NR columns, contiguous)
  Panel 1: B[0..K-1][NR..2NR-1] (next NR columns)
  ...
```

### 4.2 Workspace Size

The packed B buffer requires `K * N * sizeof(f32)` bytes — same total as
unpackaged B, but laid out differently. The workspace query in the C API
(`ks_matmul_f32_workspace_size`) accounts for this.

### 4.3 Limitations (M4)
- Only static shapes are supported (dynamic shapes deferred to M5+).
- Matmuls with their own indexing maps, such as a transposed B, are not packed.
- Columns that do not fill a panel are not packed. They are multiplied
  separately, from B's original layout.

---

## 5. Vectorization Design

### 5.1 Vector Size Selection

The inner tile N dimension (NR=32) equals VLMAX for VLEN=256/LMUL=4/f32.
This ensures:
- No tail-handling loops at the vector register level.
- `vector.transfer_read/write` of width 32 map to single `vle32.v`/`vse32.v`.
- Each step of K updates 16 rows of C with one multiply-add for each row.

The rows of C are loaded and stored in every step of K. Keeping them in registers
would need 16 groups of 4 registers, and RVV has 32 registers in all.

### 5.2 LMUL Strategy

Using LMUL=4 for compute-bound matmul:
- 4× the register width → fewer `vsetvl` transitions.
- The LLVM backend handles LMUL selection based on vector element count.
- For memory-bound ops (relu, softmax), LMUL=1 is preferred (configured via
  linalg vectorization on smaller tile sizes).

---

## 6. Testing Strategy

### 6.1 Lit tests (MLIR level)
- `tests/lit/Passes/pack.mlir`: packed panels, and columns that do not fill one.
- `tests/lit/Passes/tile.mlir`: tiles of fixed size, including partial tiles.
- `tests/lit/Passes/vectorize.mlir`: vector operations replace the linalg operations.
- `tests/lit/Passes/lower-to-rvv.mlir`: LLVM dialect output for single operations.
- `tests/lit/Passes/rvv-matmul-pipeline.mlir`: matmul through every pass and option of
  `scripts/compile-rvv.sh`.

### 6.2 QEMU correctness tests
`tests/riscv/generated_matmul.mlir` multiplies matrices of four sizes, compares
each result with plain loops and exits with 0 when all are equal. CI also checks
that the object contains vector multiply-adds.

```bash
scripts/compile-rvv.sh tests/riscv/generated_matmul.mlir generated_matmul.o
riscv64-linux-gnu-gcc -static generated_matmul.o -o generated-matmul
python tests/riscv_runner.py --binary generated-matmul --vlens 256 512
```

Expected: supported baseline VLENs produce `PASS` with identical output (bit-for-bit). VLEN=128 requires a separate non-`zvl256b` profile/build.

### 6.3 Benchmark
```bash
python tests/qemu_runner.py \
    --binary build-rvv/bin/bench_matmul_rvv \
    --vlens 256 --benchmark
```

Expected speedup over generic (scalar) target: ≥4× for 128×256×128 matmul
on QEMU VLEN=256 (LMUL=4, 32 f32 elements/cycle).

---

## 7. Cross-Compilation Setup

### 7.1 Required tools
- `ks-opt` — built from this repo (`cmake --build build --parallel`)
- `mlir-translate` — from LLVM 21 install (`/usr/lib/llvm-21/bin/mlir-translate`)
- `llc` — from LLVM 21 install with RISC-V target enabled
- `qemu-riscv64` — user-mode QEMU (`apt install qemu-user`)
- `riscv64-unknown-linux-gnu-gcc` — for linking C test harness (optional)

### 7.2 Check LLVM has RISC-V target
```bash
llc --version | grep RISCV
```

### 7.3 Driver script
`scripts/compile-rvv.sh` wraps all three stages. Set `BUILD_DIR`, `MLIR_TRANSLATE`,
or `LLC` environment variables to override defaults.

---

## 8. Alternatives Considered

| Alternative | Why rejected |
|-------------|-------------|
| LLVM autovectorization only | VLA semantics require explicit vsetvl control; autovectorizer misses LMUL optimization for compute-bound matmul |
| Custom RVV intrinsic emission | Too brittle across LLVM versions; standard vector dialect lowering is portable and maintained by the LLVM community |
| im2col packing for conv | Out of scope for M4; deferred to M6 (Edge Op Coverage) |
| ARM NEON in M4 | Secondary target; LLVM autovectorizes NEON well enough — deferred to M8 |

---

## 9. Future Work

- **M5**: INT8 quantized path — `arith.extsi` widening + INT32 accumulator.
  The pack layout is reused; tile sizes change for i8 VLMAX.
- **M6**: `ks.depthwise_conv2d` — channel-parallel RVV vectorization.
- **M9**: Double buffering (`--ks-double-buffer`) to overlap compute and memory.
