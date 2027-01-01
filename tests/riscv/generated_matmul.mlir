// Self-checking test of compiled matmuls, for the complete KS-to-RVV pipeline.
//
// Compile and run:
//   scripts/compile-rvv.sh tests/riscv/generated_matmul.mlir /tmp/matmul.o
//   riscv64-linux-gnu-gcc -static /tmp/matmul.o -o /tmp/matmul
//   python tests/riscv_runner.py --binary /tmp/matmul --vlens 256 512
//
// The operands are small whole numbers, so the results are exact and must equal
// those of the plain loops. Exit code 0 = PASS, 1 = FAIL.

// (3 * i + 5 * k) mod 7 - 3
func.func private @value_a(%i: index, %k: index) -> f32 {
  %c3 = arith.constant 3 : index
  %c5 = arith.constant 5 : index
  %c7 = arith.constant 7 : index
  %x = arith.muli %i, %c3 : index
  %y = arith.muli %k, %c5 : index
  %s = arith.addi %x, %y : index
  %r = arith.remui %s, %c7 : index
  %d = arith.subi %r, %c3 : index
  %n = arith.index_cast %d : index to i32
  %f = arith.sitofp %n : i32 to f32
  return %f : f32
}

// (2 * k + 3 * j) mod 11 - 5
func.func private @value_b(%k: index, %j: index) -> f32 {
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c5 = arith.constant 5 : index
  %c11 = arith.constant 11 : index
  %x = arith.muli %k, %c2 : index
  %y = arith.muli %j, %c3 : index
  %s = arith.addi %x, %y : index
  %r = arith.remui %s, %c11 : index
  %d = arith.subi %r, %c5 : index
  %n = arith.index_cast %d : index to i32
  %f = arith.sitofp %n : i32 to f32
  return %f : f32
}

// 16x16x32. Returns the number of wrong elements.
func.func private @one_tile() -> i32 {
  %a = tensor.generate {
  ^bb0(%i: index, %k: index):
    %v = func.call @value_a(%i, %k) : (index, index) -> f32
    tensor.yield %v : f32
  } : tensor<16x16xf32>
  %b = tensor.generate {
  ^bb0(%k: index, %j: index):
    %v = func.call @value_b(%k, %j) : (index, index) -> f32
    tensor.yield %v : f32
  } : tensor<16x32xf32>
  %c = ks.matmul %a, %b : tensor<16x16xf32>, tensor<16x32xf32>
      -> tensor<16x32xf32>

  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %rows = arith.constant 16 : index
  %depth = arith.constant 16 : index
  %cols = arith.constant 32 : index
  %zero = arith.constant 0.0 : f32
  %none = arith.constant 0 : i32
  %wrong = scf.for %i = %c0 to %rows step %c1 iter_args(%wi = %none) -> (i32) {
    %row = scf.for %j = %c0 to %cols step %c1 iter_args(%wj = %wi) -> (i32) {
      %sum = scf.for %k = %c0 to %depth step %c1
          iter_args(%acc = %zero) -> (f32) {
        %x = func.call @value_a(%i, %k) : (index, index) -> f32
        %y = func.call @value_b(%k, %j) : (index, index) -> f32
        %p = arith.mulf %x, %y : f32
        %s = arith.addf %acc, %p : f32
        scf.yield %s : f32
      }
      %actual = tensor.extract %c[%i, %j] : tensor<16x32xf32>
      %bad = arith.cmpf une, %actual, %sum : f32
      %one = arith.extui %bad : i1 to i32
      %w = arith.addi %wj, %one : i32
      scf.yield %w : i32
    }
    scf.yield %row : i32
  }
  return %wrong : i32
}

// 3x5x7. Returns the number of wrong elements.
func.func private @small() -> i32 {
  %a = tensor.generate {
  ^bb0(%i: index, %k: index):
    %v = func.call @value_a(%i, %k) : (index, index) -> f32
    tensor.yield %v : f32
  } : tensor<3x5xf32>
  %b = tensor.generate {
  ^bb0(%k: index, %j: index):
    %v = func.call @value_b(%k, %j) : (index, index) -> f32
    tensor.yield %v : f32
  } : tensor<5x7xf32>
  %c = ks.matmul %a, %b : tensor<3x5xf32>, tensor<5x7xf32>
      -> tensor<3x7xf32>

  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %rows = arith.constant 3 : index
  %depth = arith.constant 5 : index
  %cols = arith.constant 7 : index
  %zero = arith.constant 0.0 : f32
  %none = arith.constant 0 : i32
  %wrong = scf.for %i = %c0 to %rows step %c1 iter_args(%wi = %none) -> (i32) {
    %row = scf.for %j = %c0 to %cols step %c1 iter_args(%wj = %wi) -> (i32) {
      %sum = scf.for %k = %c0 to %depth step %c1
          iter_args(%acc = %zero) -> (f32) {
        %x = func.call @value_a(%i, %k) : (index, index) -> f32
        %y = func.call @value_b(%k, %j) : (index, index) -> f32
        %p = arith.mulf %x, %y : f32
        %s = arith.addf %acc, %p : f32
        scf.yield %s : f32
      }
      %actual = tensor.extract %c[%i, %j] : tensor<3x7xf32>
      %bad = arith.cmpf une, %actual, %sum : f32
      %one = arith.extui %bad : i1 to i32
      %w = arith.addi %wj, %one : i32
      scf.yield %w : i32
    }
    scf.yield %row : i32
  }
  return %wrong : i32
}

// 20x24x52. Returns the number of wrong elements.
func.func private @partial_tiles() -> i32 {
  %a = tensor.generate {
  ^bb0(%i: index, %k: index):
    %v = func.call @value_a(%i, %k) : (index, index) -> f32
    tensor.yield %v : f32
  } : tensor<20x24xf32>
  %b = tensor.generate {
  ^bb0(%k: index, %j: index):
    %v = func.call @value_b(%k, %j) : (index, index) -> f32
    tensor.yield %v : f32
  } : tensor<24x52xf32>
  %c = ks.matmul %a, %b : tensor<20x24xf32>, tensor<24x52xf32>
      -> tensor<20x52xf32>

  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %rows = arith.constant 20 : index
  %depth = arith.constant 24 : index
  %cols = arith.constant 52 : index
  %zero = arith.constant 0.0 : f32
  %none = arith.constant 0 : i32
  %wrong = scf.for %i = %c0 to %rows step %c1 iter_args(%wi = %none) -> (i32) {
    %row = scf.for %j = %c0 to %cols step %c1 iter_args(%wj = %wi) -> (i32) {
      %sum = scf.for %k = %c0 to %depth step %c1
          iter_args(%acc = %zero) -> (f32) {
        %x = func.call @value_a(%i, %k) : (index, index) -> f32
        %y = func.call @value_b(%k, %j) : (index, index) -> f32
        %p = arith.mulf %x, %y : f32
        %s = arith.addf %acc, %p : f32
        scf.yield %s : f32
      }
      %actual = tensor.extract %c[%i, %j] : tensor<20x52xf32>
      %bad = arith.cmpf une, %actual, %sum : f32
      %one = arith.extui %bad : i1 to i32
      %w = arith.addi %wj, %one : i32
      scf.yield %w : i32
    }
    scf.yield %row : i32
  }
  return %wrong : i32
}

// 130x260x164. Returns the number of wrong elements.
func.func private @cache_tiles() -> i32 {
  %a = tensor.generate {
  ^bb0(%i: index, %k: index):
    %v = func.call @value_a(%i, %k) : (index, index) -> f32
    tensor.yield %v : f32
  } : tensor<130x260xf32>
  %b = tensor.generate {
  ^bb0(%k: index, %j: index):
    %v = func.call @value_b(%k, %j) : (index, index) -> f32
    tensor.yield %v : f32
  } : tensor<260x164xf32>
  %c = ks.matmul %a, %b : tensor<130x260xf32>, tensor<260x164xf32>
      -> tensor<130x164xf32>

  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %rows = arith.constant 130 : index
  %depth = arith.constant 260 : index
  %cols = arith.constant 164 : index
  %zero = arith.constant 0.0 : f32
  %none = arith.constant 0 : i32
  %wrong = scf.for %i = %c0 to %rows step %c1 iter_args(%wi = %none) -> (i32) {
    %row = scf.for %j = %c0 to %cols step %c1 iter_args(%wj = %wi) -> (i32) {
      %sum = scf.for %k = %c0 to %depth step %c1
          iter_args(%acc = %zero) -> (f32) {
        %x = func.call @value_a(%i, %k) : (index, index) -> f32
        %y = func.call @value_b(%k, %j) : (index, index) -> f32
        %p = arith.mulf %x, %y : f32
        %s = arith.addf %acc, %p : f32
        scf.yield %s : f32
      }
      %actual = tensor.extract %c[%i, %j] : tensor<130x164xf32>
      %bad = arith.cmpf une, %actual, %sum : f32
      %one = arith.extui %bad : i1 to i32
      %w = arith.addi %wj, %one : i32
      scf.yield %w : i32
    }
    scf.yield %row : i32
  }
  return %wrong : i32
}

func.func @main() -> i32 {
  %r0 = call @one_tile() : () -> i32
  %r1 = call @small() : () -> i32
  %r2 = call @partial_tiles() : () -> i32
  %r3 = call @cache_tiles() : () -> i32
  %s0 = arith.addi %r0, %r1 : i32
  %s1 = arith.addi %s0, %r2 : i32
  %s2 = arith.addi %s1, %r3 : i32
  %zero = arith.constant 0 : i32
  %failed = arith.cmpi ne, %s2, %zero : i32
  %exit = arith.extui %failed : i1 to i32
  return %exit : i32
}
