# R3 Step-Cost Scaling and Break-Even Analysis (`M = 1..256`)

## Summary

Sweeping graph-captured forward passes across `M ∈ {1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256}` query rows on RTX 4060 Laptop explains why `dLLM` beats autoregressive decoding only when parallel token acceptance exceeds the multi-row pass overhead ratio `ms(M) / ms(1)`:

- **Bandwidth-bound plateau (`M = 1..64`):** The 28-layer BF16 cuBLAS linear floor stays nearly flat from **`12.580 ms`** at `M = 1` to **`13.309 ms`** at `M = 32` (`+5.8%`) and **`13.749 ms`** at `M = 64` (`+9.3%`) because weight streaming (`~3.09 GB` BF16 weights) dominates over FLOPs. Full passes track just above that floor: **`12.927 → 14.326 ms`** (`L = 128`) and **`12.960 → 14.888 ms`** (`L = 512`) from `M = 1` to `M = 32`.
- **Compute knee (`M ≥ 96`):** Above `M = 64`, matrix multiplications leave the memory-bandwidth plateau, lifting the cuBLAS floor to **`15.460 ms`** (`M = 96`), **`15.883 ms`** (`M = 128`), **`23.564 ms`** (`M = 192`), and **`28.600 ms`** (`M = 256`), and lifting full passes (`L = 512`) up to **`21.035 ms`** (`M = 128`) and **`38.412 ms`** (`M = 256`).
- **K2 vs stock SDPA across `M`:** Even with 2× more query rows, `M = 32` K2 CUDA attention (`14.888 ms` at `L = 512`) beats `M = 16` stock SDPA (`15.342 ms`), because dropping PyTorch mask/repeat overhead recovers more than the `16 → 32` GEMM delta.
- **Break-even vs realized `τ = 0.9` acceptance:** At `M = 32`, dLLM only needs **`1.108 tok/pass`** (`L = 128`) to **`1.149 tok/pass`** (`L = 512`) to match `M = 1` AR (`12.93–12.96 ms`). Structured **GSM8K (`2.16 tok/pass`)** clears break-even easily (leaving positive net gain through `M = 64`'s `1.155–1.264` ratio), whereas open-ended **Prose (`1.19 tok/pass`)** sits just above break-even at `M = 32` (`1.11–1.15`) and flips to a net loss past `M ≥ 48` (`1.244` at `L = 512`).

![Step-cost scaling and break-even analysis on RTX 4060 Laptop](step-cost-4060.png)

## Method and Telemetry

Measured on one unloaded **NVIDIA GeForce RTX 4060 Laptop GPU** (driver `620.85.02`, PyTorch `2.14.1+cu130`), AC mains (`ac_online: true`), `power_profile: "performance"`, warmed clocks `2535 MHz` SM / `8001 MHz` memory, `capacity = 1024`, all 5 CUDA ops enabled + `packed_qkv=True` (`M = 1` or `32k` uses K2 CUDA attention; non-32-aligned `M ∈ {2, 4, 8, 16, 48}` uses stock SDPA over `L + M`), median and IQR across `30` CUDA-event graph replays per point via [`bench/run_step_cost.py`](../../bench/run_step_cost.py). Recorded in [`2d128445`](../../results/step_cost_4060/2d12844517004a86835b5528669f6f05.jsonl) ([meta](../../results/step_cost_4060/2d12844517004a86835b5528669f6f05.meta.json)).

## Measurements

| `M` | Attn backend | `cuBLAS` floor (ms) | `L = 128` pass (ms) | `L = 128` break-even | `L = 512` pass (ms) | `L = 512` break-even |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `ours` (K2) | 12.580 | 12.927 | 1.000 | 12.960 | 1.000 |
| 2 | `torch` (SDPA) | 12.698 | 14.007 | 1.083 | 15.082 | 1.164 |
| 4 | `torch` (SDPA) | 12.754 | 14.054 | 1.087 | 15.143 | 1.169 |
| 8 | `torch` (SDPA) | 12.839 | 14.084 | 1.089 | 15.179 | 1.171 |
| 16 | `torch` (SDPA) | 12.958 | 14.223 | 1.100 | 15.342 | 1.184 |
| **32** | `ours` (K2) | **13.309** | **14.326** | **1.108** | **14.888** | **1.149** |
| 48 | `torch` (SDPA) | 13.569 | 15.071 | 1.166 | 16.127 | 1.244 |
| **64** | `ours` (K2) | **13.749** | **14.927** | **1.155** | **16.377** | **1.264** |
| 96 | `ours` (K2) | 15.460 | 16.888 | 1.306 | 18.946 | 1.462 |
| 128 | `ours` (K2) | 15.883 | 18.285 | 1.415 | 21.035 | 1.623 |
| 192 | `ours` (K2) | 23.564 | 27.163 | 2.101 | 31.135 | 2.402 |
| 256 | `ours` (K2) | 28.600 | 33.567 | 2.597 | 38.412 | 2.964 |
