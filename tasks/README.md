# Finished tasks

Work is tracked in [GitHub issues](https://github.com/pkp124/ulir-kernels/issues) and [milestones](https://github.com/pkp124/ulir-kernels/milestones).
[docs/process.md](../docs/process.md) explains how. Don't add files here.

The files in this directory are the record of milestones M0 to M6.

## Finished

| ID | Milestone | Title | Status | Priority |
|---|---|---|---|---|
| TASK-001 | M0 | Set up MLIR dialect infrastructure | Complete | P0 |
| TASK-002 | M0 | Implement Kernel dialect core | Complete | P0 |
| TASK-003 | M0/M3 | Implement matmul operation | Complete | P1 |
| TASK-004 | M3/M4 | Implement tiling and vectorization passes | Complete | P1 |
| TASK-005 | M4 | Implement RVV lowering pipeline | Complete | P1 |
| TASK-006 | M4 | Validate RVV correctness and benchmark path | Complete | P0 |
| TASK-009 | M4 | Plan RISC-V simulation verification | Complete | P1 |
| TASK-010 | M4 | Build golden reference verification infrastructure | Complete | P0 |
| TASK-011 | M4 | Add host reference execution comparator | Complete | P1 |
| TASK-012 | M4 | Compare RISC-V RVV outputs against golden references | Complete | P1 |
| TASK-007 | M5 | RISC-V quantization foundation | Complete | P1 |
| TASK-013 | M5 | Define quantized dot/GEMV C APIs and layouts | Complete | P0 |
| TASK-014 | M5 | Add quantized golden validation cases | Complete | P0 |
| TASK-015 | M5 | Add quantized RVV target profile parameters | Complete | P1 |
| TASK-016 | M5 | Implement INT8 dot/GEMV lowering | Complete | P1 |
| TASK-017 | M5 | Implement W4A8 fused dot/GEMV lowering | Complete | P1 |
| TASK-018 | M5 | Integrate generated INT8 RVV objects with the C API | Complete | P1 |
| TASK-008 | M6 | Transformer minimum kernel set | Complete | P1 |
| TASK-019 | M6 | Add elementwise add/mul ops and linalg lowering | Complete | P1 |
| TASK-020 | M6 | Add transformer helper C APIs | Complete | P1 |
| TASK-021 | M6 | Add transformer helper golden CI coverage | Complete | P1 |
| TASK-022 | M6 | Lower ks.rms_norm to vectorizable linalg/loop form | Complete | P1 |
| TASK-023 | M6 | Lower ks.softmax with numerically stable form | Complete | P1 |
| TASK-024 | M6 | Validate generated transformer helper on RVV QEMU | Complete | P1 |

## Moved to issues

| ID | Milestone | Title | Issue |
|---|---|---|---|
| TASK-025 | M7 | Adopt known-runtime-first transformer strategy | [#57](https://github.com/pkp124/ulir-kernels/issues/57) |
| TASK-026 | M7 | Pin llama.cpp runtime and model baseline | [#58](https://github.com/pkp124/ulir-kernels/issues/58) |
| TASK-027 | M7 | Route a host runtime operation through KernelSmith | [#59](https://github.com/pkp124/ulir-kernels/issues/59) |
| TASK-028 | M8 | Ratify and version the native quantized layout | [#60](https://github.com/pkp124/ulir-kernels/issues/60) |
| TASK-029 | M8 | Convert GGML Q4_0 weights to native W4A8 | [#61](https://github.com/pkp124/ulir-kernels/issues/61) |
| TASK-030 | M8 | Integrate W4A8 RVV objects behind the C API | [#62](https://github.com/pkp124/ulir-kernels/issues/62) |
| TASK-031 | M8 | Route llama.cpp quantized decode through KernelSmith | [#63](https://github.com/pkp124/ulir-kernels/issues/63) |
| TASK-032 | M8 | Validate the quantized runtime under QEMU user-mode | [#64](https://github.com/pkp124/ulir-kernels/issues/64) |
| TASK-033 | M9 | Bring up a configurable QEMU RVV system node | [#65](https://github.com/pkp124/ulir-kernels/issues/65) |
| TASK-034 | M9 | Map the runtime workload to gem5 full-system | [#66](https://github.com/pkp124/ulir-kernels/issues/66) |
