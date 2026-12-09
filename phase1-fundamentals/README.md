# Phase 1 — GPU fundamentals (weeks 1–4)

What a single Tesla T4 (free Colab tier) actually does, measured rather than read
off a datasheet. Everything is in [`phase1_fundamentals.ipynb`](phase1_fundamentals.ipynb).

- **Hardware:** Tesla T4 — 40 SMs, warp size 32, 15.6 GB, compute capability 7.5
- **Software (latest run, Dec 2026):** torch 2.14.1+cu130 · triton 3.8.0 · CUDA 13.0 · Python 3.13
- **Datasheet peaks used:** FP32 8.1 TFLOP/s · FP16 Tensor Core 65 TFLOP/s · DRAM 320 GB/s

Unless noted otherwise, the numbers below come from the notebook as committed
(CUDA-event timing, warm-up excluded, median of 10–30 runs).

## Results

### 1. Matmul scales as O(n³), roughly

| n | time (ms) | ratio vs n/2 | TFLOP/s | % of FP32 peak |
|---:|---:|---:|---:|---:|
| 1024 | 0.64 | – | 3.33 | 41% |
| 2048 | 4.49 | 7.0× | 3.83 | 47% |
| 4096 | 32.0 | 7.1× | 4.30 | 53% |
| 8192 | 269 | 8.4× | 4.09 | 50% |
| 16384 | 1829 | 6.8× | 4.81 | 59% |

The ratios stay around the ideal 8×. FP32 matmul reaches only 40–60% of the
datasheet peak. That peak assumes the boost clock, which the 70 W T4 likely cannot
hold under sustained load. I haven't logged clocks yet, so this explanation is
unverified.

### 2. CPU vs GPU (4096×4096 FP32 matmul)

CPU 1252 ms vs GPU 33.6 ms, so the GPU is **~37× faster**. Caveat: PyTorch used a
**single CPU thread** on the Colab VM, so this compares one weak CPU core with a GPU.
It is not a fair CPU-vs-GPU benchmark.

### 3. FP16 Tensor Cores (8192×8192)

| dtype | time (ms) | TFLOP/s | % of its own peak |
|---|---:|---:|---:|
| float32 | 283.4 | 3.9 | 48% |
| float16 | 47.6 | 23.1 | 36% |

Switching the dtype alone makes it **6.0× faster**, yet FP16 still reaches only about
a third of the Tensor Core peak.

### 4. Memory bandwidth with PyTorch ops (8192×8192 FP32, 268 MB)

| op | bytes moved | time (ms) | GB/s | % of peak |
|---|---:|---:|---:|---:|
| `a * 2.0` | read + write | 2.36 | 228 | 71% |
| `a.t() * 2.0` (transposed view) | read + write | 2.38 | 226 | 70% |
| `a.sum(dim=1)` (along rows) | read | 1.01 | 265 | 83% |
| `a.sum(dim=0)` (along columns) | read | 1.05 | 256 | 80% |

- Read-only reductions get 80–83% of peak. The read+write op gets about 70%.
- **Neither the transposed view nor the column reduction is slower.** PyTorch's own
  kernels hide the access pattern: the output of `a.t() * 2.0` keeps the input's
  memory layout, and column reductions are vectorized across columns. Naive
  "rows vs columns" experiments with PyTorch ops therefore show no coalescing penalty.

### 5. Coalescing penalty with a hand-written Triton kernel

Strided copy of 4M floats, where thread *i* reads element `i·stride mod n`:

| stride | 1 | 2 | 4 | 8 | 11 | 13 | 16 | 31 | 32 | 33 | 63 | 64 | 65 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| time (ms) | 0.167 | 0.255 | 0.365 | 0.673 | 0.981 | 1.12 | 1.33 | 1.54 | 1.55 | 1.53 | 1.79 | 1.45 | 1.79 |
| slowdown | 1× | 1.5× | 2.2× | 4.0× | 5.9× | 6.7× | 7.9× | 9.2× | 9.3× | 9.1× | 10.7× | 8.7× | 10.7× |

Effective bandwidth falls from 201 GB/s to about 20 GB/s. Up to a stride of 8 the
slowdown grows with the stride, because each warp touches more memory segments
and most fetched bytes are thrown away. Past a stride of ~16 it flattens out,
which fits the point where every thread's access already lands in its own segment.

*Open question:* stride 64 is faster than 63 and 65 in all three runs I have
(8.7–9.7× vs 10.7–12.0×). I can't explain this yet. It could be DRAM/L2
partition effects. Profiling it is on the Phase 2 list.

### 6. First Triton kernel: row-wise softmax

One program per row, two reductions (max, sum), and the row max subtracted for
numerical stability. It matches `torch.softmax` (`allclose`, atol 1e-5) on:

| shape | input scale | max abs error |
|---|---:|---:|
| 1823×781 | 1 | 1.1e-8 |
| 1×1 | 1 | 0 |
| 64×4097 | 1 | 1.9e-9 |
| 512×1000 | 100 | 1.8e-7 |

Performance is not measured yet. That is Phase 2 work.

## Run-to-run variation

I ran the same experiments in three Colab sessions on the same GPU model:

| | Jul 2026 | Dec 2026, old cells | Dec 2026, this notebook |
|---|---:|---:|---:|
| FP32 8192 matmul | 330 ms (41%) | 305 ms (45%) | 269 ms (50%) |
| FP16 8192 matmul | 19.8 TFLOP/s | 21.0 TFLOP/s | 23.1 TFLOP/s |
| CPU / GPU speed-up | 26× | 34× | 37× |
| 2048 → 4096 time ratio | 6.5× | **10.0×** | 7.1× |
| strided copy, stride 1 | 0.160 ms | 0.165 ms | 0.167 ms |

The memory-bound kernels are stable to within a few percent. Matmul numbers move
by up to ~20% between sessions, and one old-style run reported a 10× "doubling
ratio" that is just noise. The first two runs used `time.time()` timing and the
third used CUDA events, so the third column changes the method as well as the
session. **A single run on a shared cloud GPU is not a result.**

## What I'd do differently

- Use CUDA events or `triton.testing.do_bench` from day one, and report a median
  over several runs. (Fixed in the notebook.)
- Log the environment and GPU clocks with every result.
- Test correctness on more than one shape and input distribution.

These became the rules for [Phase 2](../README.md#phase-2).
