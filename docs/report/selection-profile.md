# Selection and fused operations — M2 profiling

## Setup and correctness

Measurements were collected on an RTX 3090 (24 GB, nominal peak bandwidth 936 GB/s) under WSL2, using CUDA Graph benchmarks and Nsight Compute 2025.4.1. The four-stage implementation passed 27 operation tests (including golden logits and a new cross-chunk rounded-tie case) and three live-generation tests covering five prompts at thresholds 0.7, 0.9 and 1.0.

## K1 design

The M1 ATen softmax/max path processed all 32 logits rows. M2 processes at most eight slot-associated rows, using 38 chunks of up to 4096 logits per row. Each 256-thread block computes a local maximum and FP32 exponential sum. A second kernel merges the partial results using rescaled exponential sums. The candidate kernel skips a chunk when the BF16-rounded probability of its maximum is strictly below the rounded global maximum probability. For finite logits and a positive normalization sum, monotonicity of exponential and rounding means no entry in such a chunk can tie the winner under the computed normalization. Other chunks are scanned and the minimum matching index is retained. This preserves rounded ties under the computed probabilities; FP32 reduction-order differences from PyTorch remain a potential boundary risk, checked empirically by the tests. A final warp applies the rounded threshold, forces the leftmost most-confident eligible slot, and writes tokens and statistics. Window bounds remain on the device and all launches use the current stream.

## CUDA Graph benchmarks

Times in microseconds; bandwidth in GB/s is the harness's nominal effective bandwidth, not measured DRAM throughput.

| Operation | M | CUDA time | Torch time | Speedup | CUDA GB/s | Torch GB/s |
|---|---:|---:|---:|---:|---:|---:|
| SiLU × mul | 1 | 7.712 | 6.592 | 0.85 | 6.97 | 8.16 |
| SiLU × mul | 32 | 7.168 | 8.192 | 1.14 | 240.00 | 210.00 |
| SiLU × mul | 64 | 7.648 | 10.240 | 1.34 | 449.87 | 336.00 |
| Add + RMSNorm | 1 | 18.432 | 37.312 | 2.02 | 0.83 | 0.41 |
| Add + RMSNorm | 32 | 19.456 | 21.504 | 1.11 | 20.37 | 18.43 |
| Add + RMSNorm | 64 | 20.368 | 27.536 | 1.35 | 38.76 | 28.67 |
| Select commit | 32 | 17.408 | 132.528 | 7.61 | 139.66 | 18.35 |

The K1 nominal byte count is 2,431,260 bytes; it does not count all candidate rereads or the full PyTorch softmax traffic. Small workloads may remain cached during graph replay. K3 uses 128-bit vectorized accesses where aligned, with scalar fallbacks. Small-shape results vary between runs; in particular, RMSNorm's PyTorch M=1 latency was substantially lower in a preliminary run.

## Nsight Compute: K1

Means over three executions per kernel, from the full raw CSV report. DRAM reads are profiler counters in decimal MB.

| Kernel | Blocks | Threads/block | Duration (us) | Achieved occupancy (%) | DRAM reads (MB) |
|---|---:|---:|---:|---:|---:|
| Partial | 304 | 256 | 8.448 | 66.12 | 2.5424 |
| Merge | 8 | 32 | 3.883 | 2.49 | 0.0229 |
| Candidate | 304 | 256 | 11.168 | 55.80 | 0.1625 |
| Commit | 1 | 32 | 5.077 | 2.35 | 0.0745 |

Total profiled kernel duration is 28.576 us, with approximately 2.802 MB of DRAM reads, or 98.1 GB/s read bandwidth (10.5% of nominal peak) across the summed profiled kernel durations. Partial reduction alone achieves about 301 GB/s DRAM read bandwidth. These are profiler-derived read-only rates, not graph replay bandwidth. Candidate DRAM reads are much smaller than partial reads, consistent with pruning and/or caching; without an unpruned control this does not isolate the benefit of pruning. Candidate selection accounts for 39% of profiled duration. Merge and commit together account for 31%, motivating launch fusion. Profiling replay conditions differ from graph benchmarks, so the two latency measurements should not be directly subtracted.

## Fusion experiment

A three-stage variant combines merge and candidate by redundantly computing the row reduction within candidate blocks. Three graph benchmark runs at commit `b99b2c77180bbe8081b4556131dd6c947965cf6f` measured 18.432, 18.432 and 20.480 us (median 18.432 us). SM clock metadata was 1935 MHz, with memory clocks of 9501–9751 MHz. The median was 5.9% higher than the four-stage measurement of 17.408 us. Extra reduction work may offset launch savings; timing variability and the lack of repeated matched four-stage runs prevent a definitive causal conclusion. The four-stage version is preferred because fusion did not demonstrate a benefit.

## RMSNorm investigation

| M | Profiled rms_vec duration (us) | Achieved occupancy (%) | DRAM reads (KB) |
|---|---:|---:|---:|
| 1 | 4.064 | 18.64 | 64.13 |
| 32 | 4.309 | 18.22 | 245.12 |
| 64 | 4.768 | 16.81 | 430.63 |

Random initialization kernels were excluded. The one-block-per-row design launches fewer blocks than the 82 SMs on the RTX 3090, limiting parallelism. The kernel durations are substantially lower than the graph benchmark latencies (18–20 us), but the different profiling and timing conditions do not establish the source of the discrepancy. No additional RMSNorm optimization is claimed.

## Limitations

The 7.61x K1 speedup is against the PyTorch backend, not against M1. A controlled RTX 3090 M1 K1 baseline and an unpruned candidate ablation were not collected. The four-stage benchmark commit should be checked against its local metadata before submission. Cross-GPU baselines and final Euler benchmarks are M3 work.
