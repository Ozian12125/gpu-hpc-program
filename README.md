# GPU & HPC learning program

A self-designed program on GPU systems and distributed training, built around one rule:
**measure before trusting.** Every claim here comes with the notebook that produced it,
run on free hardware (Colab T4, Kaggle 2×T4).

Author: Halit Ozan Şahingöz, Computer Engineering, Istanbul Technical University

## Phase 1 — GPU fundamentals (done, June–July 2026)

[`phase1-fundamentals/`](phase1-fundamentals/)

- Matmul scaling (≈O(n³)) and how far FP32 / FP16 Tensor Core matmul gets from the T4's peak
- DRAM bandwidth: 70–83% of peak with plain PyTorch ops, and why they show no coalescing penalty
- Coalescing penalty: a strided Triton copy runs up to ~11× slower than the contiguous one
- Run-to-run variation across three Colab sessions
- First Triton kernel: row-wise softmax, checked against PyTorch

## Phase 2

*In progress.* The focus moves from writing kernels to verifying them, and from one
GPU to many:

- a benchmark/correctness harness and a T4 roofline
- AI-generated kernels (fused softmax / LayerNorm, matmul) tested against PyTorch eager and `torch.compile`
- MPI basics and a hand-written ring all-reduce
- NCCL and DDP communication/compute overlap on 2×T4

## Running

Open a notebook in Colab, choose *Runtime → Change runtime type → T4 GPU*, then *Run all*.
