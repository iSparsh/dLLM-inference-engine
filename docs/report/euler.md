# Euler RTX 4000 Ada results

Results from the [Euler job kit](../../scripts/euler/README.md). Every job has run. The test suite and GSM8K subset used commit `11617c9`. The engine, kernel and grid benchmarks used `2005de1`, which changes no engine code.

## Correctness suite (`run_tests.sh`, job 145859)

On the RTX 4000 Ada Generation, all 322 tests passed in 247 s. All 27 real-model golden cases were extracted and none were skipped. See [`test_summary.json`](../../results/euler/run_tests/145859/test_summary.json) and the [pytest log](../../results/euler/run_tests/145859/pytest.log).

## Seeded GSM8K subset (`eval_gsm8k_subset.sh --seed 759 --n 50`, job 145777)

This job ran on the 70 W RTX 4000 SFF Ada at τ = 0.9 with a 512-token budget. Accuracy uses [`eval/hand_grades.jsonl`](../../eval/hand_grades.jsonl).

| Setting | Correct | Accuracy (95% Wilson) | Tokens per pass | tok/s |
|---|---:|---|---:|---:|
| dLLM, reference | 29/50 | 58% (44–71%) | 2.05 | 114.6 |
| dLLM, our engine | 28/50 | 56% (42–69%) | 2.15 | 153.2 |
| AR, reference | 36/50 | 72% (58–83%) | 1.00 | 65.2 |
| AR, our engine | 35/50 | 70% (56–81%) | 1.00 | 79.8 |

| Paired comparison | Identical tokens | Only A right / only B right | McNemar p |
|---|---:|---:|---:|
| dLLM ours vs reference | 22/50 | 1 / 2 | 1.000 |
| AR ours vs reference | 24/50 | 1 / 2 | 1.000 |
| dLLM ours vs AR ours | — | 3 / 10 | 0.092 |

These results match the RTX 4060 findings in [accuracy.md](accuracy.md):
- Our engines don't change accuracy.
- Our engines speed up the dLLM by 1.34× (1.31× on the 4060) and AR decoding by 1.22×.
- The dLLM is about 1.9× faster than AR but less accurate. At n = 50 the accuracy gap isn't significant.

The engine runs recorded lower SM clocks (1710–1725 MHz) than the reference runs (2070–2100 MHz).

Reproduce the summary:

```bash
uv run --locked python scripts/euler/summarize_euler.py gsm8k results/euler/eval_gsm8k_subset/145777
```

## Engine ablation and step cost (`bench_engine.sh`, job 146153)

This job ran on the RTX 4000 Ada Generation (2310–2325/8551 MHz) with the defaults: 10 GSM8K prompts, τ = 0.9, capacity 1024, three fresh processes per row, and 30 replays per step-cost point. Results are in [`results/euler/bench_engine/146153/`](../../results/euler/bench_engine/146153/).

| Stage | Tokens | Passes | Captures | Median ms/pass (min–max) | Median tok/s | Speedup (tok/s) |
|---|---:|---:|---:|---|---:|---:|
| Reference (HF) | 1912 | 920 | — | 15.14 (15.03–15.16) | 137.2 | 1.00× |
| Stage-1 graphs (stock ops) | 1912 | 920 | 6 | 13.46 (13.44–13.46) | 154.4 | 1.13× |
| + K1 + SiLU·mul | 1912 | 920 | 6 | 13.26 (13.24–13.26) | 156.7 | 1.14× |
| + RoPE/KV write | 1912 | 920 | 6 | 12.58 (12.56–12.58) | 165.2 | 1.20× |
| + K2 v3 (bucket 256) | 1882 | 933 | 6 | 11.96 (11.95–11.96) | 168.7 | 1.23× |
| + K2 v3 (no buckets) | 1882 | 933 | 2 | 12.12 (12.12–12.12) | 166.4 | 1.21× |
| + `add_rmsnorm` (all 5 ops) | 1962 | 1007 | 2 | 11.36 (11.36–11.36) | 171.4 | 1.25× |
| + packed QKV | 1908 | 945 | 2 | 11.15 (11.15–11.15) | 181.1 | 1.32× |
| + P2 commit+denoise (final) | 1930 | 926 | 3 | 11.19 (11.19–11.19) | 186.3 | 1.36× |

Compared with the RTX 4060 [waterfall](waterfall.md):
- Every step lowers ms/pass in the same order. The reference-to-packed-QKV gain is 1.36× (15.14 → 11.15 ms/pass), against 1.23× on the 4060 (17.79 → 14.45).
- Stage-1 graphs match the reference's pass and token counts exactly and save 1.68 ms/pass (0.87 on the 4060).
- Dropping the length buckets costs 0.16 ms/pass (0.11–0.12 on the 4060).
- Pass counts vary more between rows than on the 4060, so compare rows by ms/pass. One prompt, `gsm8k-0052`, takes 114 passes (210 tokens) through the K2 rows, 209 passes (308 tokens) with all 5 ops, 132 passes (206 tokens) with packed QKV, and 175 passes (279 tokens) with P2.
- P2 verified 54 of 60 seeds. It cuts passes by 7.6% on the other nine prompts (813 → 751) but only 2.0% in total (945 → 926), against 6.1% on the 4060.

Step-cost sweep (5 ops + packed QKV; `M ∈ {2, 4, 8, 16, 48}` uses stock SDPA):

| M | Attn | cuBLAS floor (ms) | L=128 pass (ms) | L=128 break-even | L=512 pass (ms) | L=512 break-even |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ours | 9.514 | 9.889 | 1.000 | 9.898 | 1.000 |
| 2 | torch | 9.651 | 10.913 | 1.103 | 11.719 | 1.184 |
| 4 | torch | 9.693 | 10.951 | 1.107 | 11.773 | 1.189 |
| 8 | torch | 9.757 | 10.944 | 1.107 | 11.771 | 1.189 |
| 16 | torch | 9.857 | 11.047 | 1.117 | 11.888 | 1.201 |
| 32 | ours | 10.047 | 11.049 | 1.117 | 11.164 | 1.128 |
| 48 | torch | 10.239 | 11.510 | 1.164 | 12.309 | 1.244 |
| 64 | ours | 10.391 | 11.488 | 1.162 | 12.105 | 1.223 |
| 96 | ours | 10.826 | 11.986 | 1.212 | 13.305 | 1.344 |
| 128 | ours | 11.155 | 12.806 | 1.295 | 14.535 | 1.468 |
| 192 | ours | 12.428 | 14.688 | 1.485 | 17.379 | 1.756 |
| 256 | ours | 13.378 | 16.585 | 1.677 | 19.769 | 1.997 |

Compared with the RTX 4060 [step-cost sweep](step-cost.md):
- The cuBLAS floor has the same plateau: +5.6% at M = 32 and +9.2% at M = 64 (+5.8% and +9.3% on the 4060).
- Break-even at M = 32 is 1.117 tok/pass at L = 128 and 1.128 at L = 512 (1.108 and 1.149 on the 4060).
- The M = 1 floor is 1.32× lower than the 4060's 12.58 ms. Peak memory bandwidth is about 1.34× higher (342 vs 256 GB/s, from the recorded 8551 MHz memory clock and the 160-bit bus the [probe](../../scripts/euler/probe_122802.txt) reports for the SFF card).
- The compute knee is gentler. The M = 256 floor is 1.41× the M = 1 floor, against 2.27× on the 4060. The Euler card has 48 SMs and the 4060 has 24.

```bash
uv run --locked python scripts/euler/summarize_euler.py engine results/euler/bench_engine/146153
```

## Kernel microbenchmarks (`bench_kernels.sh`, job 146152)

This job ran on the RTX 4000 Ada Generation. All timings are CUDA Graph replays. Results are in [`results/euler/bench_kernels/146152/`](../../results/euler/bench_kernels/146152/).

| Operator | M | L | `ours` (ms) | `torch` (ms) | Speedup |
|---|---:|---:|---:|---:|---:|
| `add_rmsnorm` | 1 | 97 | 0.0092 | 0.0133 | 1.44× |
| `add_rmsnorm` | 32 | 128 | 0.0092 | 0.0164 | 1.78× |
| `add_rmsnorm` | 64 | 160 | 0.0092 | 0.0174 | 1.89× |
| `rope_kv_write` | 1 | 97 | 0.0092 | 0.0245 | 2.66× |
| `rope_kv_write` | 32 | 128 | 0.0094 | 0.0276 | 2.95× |
| `rope_kv_write` | 64 | 160 | 0.0092 | 0.0287 | 3.11× |
| `silu_mul` | 1 | 97 | 0.0092 | 0.0092 | 0.99× |
| `silu_mul` | 32 | 128 | 0.0092 | 0.0092 | 1.00× |
| `silu_mul` | 64 | 160 | 0.0092 | 0.0113 | 1.22× |
| `select_commit` | 32 | 128 | 0.0154 | 0.0962 | 6.26× |

Many small-kernel timings are 0.0092 ms, nine steps of the 1.024 µs timer, so those ratios are limited by timer resolution.

K2 `block_attention` sweep (ms/layer). `hf_cat` is the Hugging Face attention path and the fair baseline. `torch` walks the full cache capacity.

| M | L | `ours` | `hf_cat` | `torch` | Speedup vs `hf_cat` |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.0132 | 0.0266 | 0.2437 | 2.02× |
| 1 | 256 | 0.0132 | 0.0338 | 0.2437 | 2.56× |
| 1 | 512 | 0.0137 | 0.0481 | 0.2437 | 3.51× |
| 1 | 1024 | 0.0143 | 0.0758 | 0.2437 | 5.29× |
| 1 | 2048 | 0.0164 | 0.1300 | 0.2427 | 7.94× |
| 1 | 4096 | 0.0260 | 0.2447 | 0.2427 | 9.41× |
| 32 | 128 | 0.0287 | 0.0317 | 0.2591 | 1.11× |
| 32 | 256 | 0.0287 | 0.0417 | 0.2591 | 1.46× |
| 32 | 512 | 0.0297 | 0.0573 | 0.2591 | 1.93× |
| 32 | 1024 | 0.0470 | 0.0901 | 0.2591 | 1.92× |
| 32 | 2048 | 0.0819 | 0.1536 | 0.2601 | 1.88× |
| 32 | 4096 | 0.1505 | 0.2877 | 0.2601 | 1.91× |
| 64 | 128 | 0.0287 | 0.0328 | 0.2734 | 1.14× |
| 64 | 256 | 0.0297 | 0.0410 | 0.2738 | 1.38× |
| 64 | 512 | 0.0471 | 0.0594 | 0.2738 | 1.26× |
| 64 | 1024 | 0.0819 | 0.0932 | 0.2744 | 1.14× |
| 64 | 2048 | 0.1505 | 0.1608 | 0.2755 | 1.07× |
| 64 | 4096 | 0.3041 | 0.3011 | 0.2764 | 0.99× |

Compared with the RTX 4060 [attention sweep](waterfall.md):
- At M = 1 and M = 32 K2 wins at every length, as on the 4060. The M = 32 lead at L = 4096 is larger here (1.91× against 1.58×).
- At M = 64 K2 stays ahead through L = 2048 and ties at L = 4096. On the 4060 it falls behind `hf_cat` from L = 512. The crossover depends on the GPU.

```bash
uv run --locked python scripts/euler/summarize_euler.py kernels results/euler/bench_kernels/146152
```

## Throughput grid (`bench_grid.sh`, job 146333)

This job ran on the RTX 4000 Ada Generation (2355–2370/8551 MHz) with the defaults: 10 prompts per suite, one run per setting, a 512-token budget and capacity 1024. Results are in [`results/euler/bench_grid/146333/`](../../results/euler/bench_grid/146333/).

| Setting | GSM8K tok/pass | GSM8K ms/pass | GSM8K tok/s | GSM8K P2 hits | Prose tok/pass | Prose ms/pass | Prose tok/s | Prose P2 hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dLLM reference, τ = 1.0 | 0.993 | 14.83 | 66.95 | — | 0.997 | 14.91 | 66.87 | — |
| dLLM reference, τ = 0.9 | 2.078 | 14.93 | 139.24 | — | 1.186 | 14.87 | 79.75 | — |
| dLLM reference, τ = 0.7 | 2.832 | 14.88 | 190.33 | — | 1.349 | 14.82 | 91.05 | — |
| dLLM our engine, τ = 1.0 | 1.022 | 11.13 | 91.85 | 93.1% | 1.015 | 11.14 | 91.14 | 71.2% |
| dLLM our engine, τ = 0.9 | 2.084 | 11.15 | 186.89 | 90.0% | 1.211 | 11.15 | 108.61 | 73.8% |
| dLLM our engine, τ = 0.7 | 3.017 | 11.18 | 269.70 | 94.2% | 1.391 | 11.15 | 124.78 | 69.2% |
| AR reference | 1.000 | 13.63 | 73.35 | — | 1.000 | 13.45 | 74.34 | — |
| AR our engine | 1.000 | 9.95 | 100.46 | — | 1.000 | 9.95 | 100.54 | — |

Compared with the RTX 4060 [grid](g4-grid.md):
- Our AR engine is 1.35–1.37× faster than the AR reference (1.21× on the 4060).
- At τ = 0.9 our dLLM engine is 1.86× faster than our AR engine on GSM8K (1.94× on the 4060) and 8.0% faster on prose (6.3% on the 4060).
- At τ = 1.0 our AR engine beats our dLLM engine on both suites, as on the 4060.
- Our dLLM engine is 1.34–1.36× faster than the dLLM reference at τ = 0.9.

```bash
uv run --locked python scripts/euler/summarize_euler.py grid results/euler/bench_grid/146333
```
