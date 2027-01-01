// RUN: %ks-opt %s --ks-vectorize=require-vectorized=true -verify-diagnostics

func.func @dynamic_matmul(%A: tensor<?x?xf32>, %B: tensor<?x?xf32>,
                          %C: tensor<?x?xf32>) -> tensor<?x?xf32> {
  // expected-error @+1 {{ks-vectorize: cannot vectorize this operation}}
  %D = linalg.matmul ins(%A, %B : tensor<?x?xf32>, tensor<?x?xf32>)
                     outs(%C : tensor<?x?xf32>) -> tensor<?x?xf32>
  return %D : tensor<?x?xf32>
}
