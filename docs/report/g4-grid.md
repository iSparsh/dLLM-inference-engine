# G4 Final Benchmark Grid, `llama.cpp` Calibration, and Speed–Accuracy Pareto Frontier

All G4 runs execute the locked final engine mix (**CUDA Graphs + all 5 custom CUDA operators + packed QKV + P2**, with P1 `early_stop=True` always active for dLLM; **CUDA Graphs + all 5 CUDA ops + packed QKV** for AR) on **NVIDIA GeForce RTX 4060 Laptop GPU** under **AC power (`ac_online: true`)** and **`powerprofilesctl = performance`** (`2505–2520 MHz` SM, `8001 MHz` memory clock).

## Headline Findings

1. **Final dLLM optimization waterfall (`10 GSM8K prompts`, $\tau = 0.9$, $N = 3$):** Per-pass latency drops from **`17.79 ms`** (`115.4 tok/s`, HF Reference) to **`14.45 ms`** (`140.5 tok/s`, G2 5-op + Packed QKV), and adding **P2 speculative 64-row commit+denoise** lowers passes from `917 → 861` (`14.51 ms/pass`), reaching **`148.5 tok/s` (`1.29×` over HF Reference)** on this fixed 10-prompt slice (and **`149.93 tok/s`** across full GSM8K-100, **`+30.85%`** over HF Reference `114.58 tok/s`). As corrected in [p1-p2-p3.md](p1-p2-p3.md), **P1 (`early_stop=True`) is behavior-matching** already present since Stage 1 and is **not** stacked on top of G2.
2. **Workload dependence (`GSM8K` vs non-math `prose`):** Parallel diffusion acceptance varies dramatically by domain at identical $\tau = 0.9$:
   - On structured **GSM8K math**, `dLLM Ours` commits **`2.156 tok/pass`** (`89.7%` P2 hit rate) for **`148.46 tok/s`** — **`1.94×`** our CUDA-graph `AR Ours` (**`76.60 tok/s`**) and **`2.04×`** CUDA `llama.cpp` BF16 end-to-end (**`72.65 tok/s`**).
   - On **open-ended prose** (`eval/prose_prompts.jsonl`), token uncertainty increases and `dLLM Ours` drops to **`1.189 tok/pass`** (`67.0%` P2 hit rate) for **`81.77 tok/s`** — only **`+6.3%`** above `AR Ours` (**`76.93 tok/s`**), while `dLLM HF Ref` (**`65.17 tok/s`**) nearly ties `AR HF Ref` (**`63.74 tok/s`**).
   - At conservative $\tau = 1.0$ (~`1.02 tok/pass`), `AR Ours` (**`76.60–76.93 tok/s`**) **beats `dLLM Ours`** (`70.55 / 70.01 tok/s`) on both suites because an $M = 32$ block pass takes `14.47–14.53 ms` vs `13.00–13.06 ms` for an $M = 1$ AR pass.
3. **CUDA `llama.cpp` calibration (`b1-792fcf4`):** Synthetic BF16 `llama-bench` (`-p 128 -n 128 -fa 1 -ngl 99`) measures **`6169.23 tok/s` prefill** and **`75.68 tok/s` decode (`tg128`)** on RTX 4060 Laptop (matching October's `76.04 tok/s` synthetic pilot), and single-turn `llama-cli` on the real 10 GSM8K and 10 prose prompts achieves **`72.65 / 72.71 tok/s` end-to-end** (`73.63 / 73.68 tok/s` decode). Our PyTorch + CUDA Graph + custom-kernel **`AR Ours`** matches or edges past CUDA `llama.cpp` at **`76.60 / 76.93 tok/s`** (grid) and **`76.79 tok/s`** (`GSM8K-100`).
4. **Full GSM8K-100 speed vs. accuracy frontier:** Across $\tau \in \{1.0, 0.9, 0.8\}$, `dLLM Ours` preserves task accuracy (`63/100`, `60/100`, `63/100`, McNemar $p \ge 0.727$ vs `dLLM HF Ref` $\tau = 0.9$ `61/100`) while climbing from **`70.49 → 149.93 → 173.90 tok/s`**, and hits **`201.50 tok/s`** at $\tau = 0.7$ (`55/100`, McNemar $p = 0.263$). `Qwen2.5-1.5B-Instruct` AR occupies a statistically distinct higher accuracy tier: **`74/100`** (`64.29 tok/s`) for HF Reference and **`76/100`** (**`76.79 tok/s`**, McNemar $p = 0.727$ vs AR Ref) for `AR Ours`.

---

## 1. Final Optimization Waterfall (`10 GSM8K prompts`, $\tau = 0.9$, $N = 3$)

![Fast-dLLM v2 1.5B Final Optimization Waterfall](final-waterfall.png)

Data aggregated from [`results/waterfall/`](../../results/waterfall/) and [`results/g3_p1_p2/`](../../results/g3_p1_p2/) via [`bench/plot_final_waterfall.py`](../../bench/plot_final_waterfall.py) (`N = 3` fresh subprocesses per stage):

| Stage | Tokens | Passes | Median ms/pass (min–max) | Median tok/s (min–max) | Speedup vs HF Ref | Source |
| --- | ---: | ---: | --- | --- | ---: | --- |
| HF Reference (`generate`, dynamic KV) | 1,885 | 918 | 17.79 (17.76–17.90) | 115.4 (114.7–115.6) | 1.00× | [`results/waterfall/`](../../results/waterfall/) |
| Stage 1: Static Cache + CUDA Graphs (stock) | 1,885 | 918 | 16.92 (16.92–16.94) | 121.3 (121.2–121.4) | 1.05× | [`results/waterfall/`](../../results/waterfall/) |
| + K1 `SelectCommit` + `SiLU*Mul` | 1,885 | 918 | 16.61 (16.60–16.71) | 123.6 (122.9–123.7) | 1.07× | [`results/waterfall/`](../../results/waterfall/) |
| + `RoPE + KV Write` | 1,885 | 918 | 16.00 (16.00–16.00) | 128.3 (128.3–128.3) | 1.11× | [`results/waterfall/`](../../results/waterfall/) |
| + K2 `Block Attention` (drop buckets) | 1,880 | 929 | 15.34 (15.34–15.34) | 131.9 (131.9–132.0) | 1.14× | [`results/waterfall/`](../../results/waterfall/) |
| + `Add + RMSNorm` (all 5 CUDA ops) | 1,865 | 939 | 14.64 (14.64–14.64) | 135.6 (135.6–135.7) | 1.17× | [`results/waterfall/`](../../results/waterfall/) |
| + Packed QKV (G2 Final) | 1,861 | 917 | 14.45 (14.44–14.45) | 140.5 (140.5–140.5) | 1.22× | [`results/waterfall/`](../../results/waterfall/) |
| **+ P2 Speculative Commit (G4 Final)** | **1,856** | **861** | **14.51 (14.51–14.52)** | **148.5 (148.5–148.6)** | **1.29×** | [`results/g3_p1_p2/`](../../results/g3_p1_p2/) |

---

## 2. Benchmark Grid: GSM8K Reasoning vs. Non-Math Prose (`RTX 4060 Laptop`)

![dLLM vs AR Throughput Grid across GSM8K and Prose](grid-4060.png)

Generated with [`bench/run_grid.py`](../../bench/run_grid.py) (`N = 3` fresh subprocesses per setting, `max_new_tokens = 512`, `capacity = 1024`) over [`eval/gsm8k_100.jsonl`](../../eval/gsm8k_100.jsonl) (`10` prompts) and [`eval/prose_prompts.jsonl`](../../eval/prose_prompts.jsonl) (`10` prompts), summarized in [`results/grid_4060/summary.json`](../../results/grid_4060/summary.json):

| Suite | Setting | Model | Engine | $\tau$ | Tokens | Passes | tok/pass | ms/pass | Median tok/s (min–max) | P2 hit rate |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `gsm8k` | `dllm_ref_tau1.0` | dLLM | HF Ref | 1.0 | 1,838 | 1,850 | 0.994 | 17.782 | 55.87 (55.49–55.91) | — |
| `gsm8k` | `dllm_ref_tau0.9` | dLLM | HF Ref | 0.9 | 1,885 | 918 | 2.053 | 17.804 | 115.33 (115.20–115.54) | — |
| `gsm8k` | `dllm_ref_tau0.7` | dLLM | HF Ref | 0.7 | 2,172 | 747 | 2.908 | 17.880 | 162.62 (162.48–162.71) | — |
| `gsm8k` | `dllm_ours_tau1.0` | dLLM | Ours | 1.0 | 1,811 | 1,774 | 1.021 | 14.469 | 70.55 (70.28–70.57) | 92.9% |
| `gsm8k` | `dllm_ours_tau0.9` | dLLM | Ours | 0.9 | 1,856 | 861 | 2.156 | 14.520 | **148.46** (148.45–148.47) | 89.7% |
| `gsm8k` | `dllm_ours_tau0.7` | dLLM | Ours | 0.7 | 2,175 | 695 | 3.129 | 14.588 | **214.53** (214.49–214.53) | 94.1% |
| `gsm8k` | `ar_ref` | AR | HF Ref | — | 2,576 | 2,576 | 1.000 | 15.771 | 63.41 (63.36–63.55) | — |
| `gsm8k` | `ar_ours` | AR | Ours | — | 2,472 | 2,472 | 1.000 | 13.055 | **76.60** (76.07–76.82) | — |
| `prose` | `dllm_ref_tau1.0` | dLLM | HF Ref | 1.0 | 3,361 | 3,376 | 0.996 | 17.925 | 55.54 (54.60–55.67) | — |
| `prose` | `dllm_ref_tau0.9` | dLLM | HF Ref | 0.9 | 3,464 | 2,974 | 1.165 | 17.872 | 65.17 (65.02–65.20) | — |
| `prose` | `dllm_ref_tau0.7` | dLLM | HF Ref | 0.7 | 3,380 | 2,489 | 1.358 | 17.879 | 75.96 (75.78–76.01) | — |
| `prose` | `dllm_ours_tau1.0` | dLLM | Ours | 1.0 | 3,549 | 3,490 | 1.017 | 14.526 | 70.01 (70.00–70.01) | 64.2% |
| `prose` | `dllm_ours_tau0.9` | dLLM | Ours | 0.9 | 3,753 | 3,156 | 1.189 | 14.543 | **81.77** (81.61–81.77) | 67.0% |
| `prose` | `dllm_ours_tau0.7` | dLLM | Ours | 0.7 | 3,520 | 2,472 | 1.424 | 14.526 | **98.03** (98.02–98.03) | 67.6% |
| `prose` | `ar_ref` | AR | HF Ref | — | 2,650 | 2,650 | 1.000 | 15.690 | 63.74 (63.72–63.91) | — |
| `prose` | `ar_ours` | AR | Ours | — | 2,742 | 2,742 | 1.000 | 12.998 | **76.93** (76.93–76.94) | — |

### Key Analytical Takeaways from the Grid

- **Why AR keeps `1.000 tok/pass` with lower `ms/pass`:** At $M = 1$, our AR engine pays `13.00–13.06 ms/pass` (`-17.2%` vs HF AR's `15.69–15.77 ms/pass`), directly tracking the `~12–13 ms` BF16 cuBLAS weight-streaming floor (`3.09 GB` weights / RTX 4060 memory bandwidth).
- **Why dLLM's advantage is workload-dependent:** Each dLLM $M = 32$ pass (`14.47–14.59 ms`) costs ~`1.5 ms` (`~11%`) more than AR's $M = 1$ pass (`~13.0 ms`), so dLLM needs `tok/pass > 1.12` just to break even on speed. Formatted step-by-step math (`gsm8k`) provides high local predictability (`2.16–3.13 tok/pass`), whereas open-ended prose has high entropy (`1.19–1.42 tok/pass`) and roughly `2.5×` longer dLLM completions (`3,520–3,753` tokens vs AR's `2,650–2,742`) at the same 512-token cap.

---

## 3. CUDA `llama.cpp` Baseline & Calibration (`RTX 4060 Laptop`)

Measured with [`bench/run_llamacpp.py`](../../bench/run_llamacpp.py) against local CUDA `llama.cpp` (`commit 792fcf4`, `-ngl 99 -fa 1`) recorded in [`results/llamacpp_4060/`](../../results/llamacpp_4060/):

| Benchmark / Suite | Model Format | Prefill / `pp128` | Decode / `tg128` | End-to-End (prompt + decode) | Artifact |
| --- | --- | ---: | ---: | ---: | --- |
| `llama-bench` (`-p 128 -n 128 -r 5`) | Qwen2.5-1.5B-Instruct BF16 | `6169.23 tok/s` (`±267.19`) | **`75.68 tok/s`** (`±0.03`) | — | [`llama_bench.json`](../../results/llamacpp_4060/llama_bench.json) |
| `llama-bench` (`-p 128 -n 128 -r 5`) | Qwen2.5-1.5B-Instruct F16 | `5909.69 tok/s` (`±104.01`) | **`75.20 tok/s`** (`±1.18`) | — | [`llama_bench.json`](../../results/llamacpp_4060/llama_bench.json) |
| `llama-cli` real prompts (`10` GSM8K, greedy) | BF16 GGUF (`2,902` tokens) | `1283–1889 tok/s` | `73.63 tok/s` | **`72.65 tok/s`** | [`llama_cli_prompts.meta.json`](../../results/llamacpp_4060/llama_cli_prompts.meta.json) |
| `llama-cli` real prompts (`10` Prose, greedy) | BF16 GGUF (`2,707` tokens) | `615–723 tok/s` | `73.68 tok/s` | **`72.71 tok/s`** | [`llama_cli_prompts.meta.json`](../../results/llamacpp_4060/llama_cli_prompts.meta.json) |

Comparing equal single-batch real workloads: our PyTorch + CUDA Graph + custom-kernel **`AR Ours`** (`76.60` / `76.93` tok/s) runs cleanly within `+5%` of `llama.cpp` CUDA end-to-end (**`72.65` / `72.71` tok/s**) and matches `llama-bench` synthetic `tg128` (**`75.68` tok/s**), validating that both BF16 AR paths saturate the RTX 4060 Laptop memory bandwidth limit rather than losing time to framework overhead.

---

## 4. Full GSM8K-100 Speed vs. Accuracy Pareto Frontier

![Speed vs Accuracy Pareto Frontier on GSM8K-100](speed-vs-accuracy-4060.png)

All 100-problem runs graded with [`dllm/hand_grades.py`](../../dllm/hand_grades.py) + [`eval/analyze.py`](../../eval/analyze.py) across [`results/g2_gsm8k_4060/`](../../results/g2_gsm8k_4060/), [`results/g3_gsm8k_4060/`](../../results/g3_gsm8k_4060/), and [`results/g4_gsm8k_4060/`](../../results/g4_gsm8k_4060/):

| Model & Backend | $\tau$ | Acc (95% Wilson CI) | McNemar $p$ vs `dLLM Ref 0.9` | McNemar $p$ vs `AR Ref` | Tokens | Passes | tok/pass | End-to-End tok/s | Metadata |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `AR HF Reference` | — | **74/100** (64.6–81.6%) | `0.011` | `1.000` | 24,442 | 24,342* | 1.004 | 64.29 | [`1baf817e`](../../results/g4_gsm8k_4060/1baf817eb4a6405f94bd11d9ac4e3410.meta.json) |
| **`AR Ours` (All + Packed)** | — | **76/100** (66.8–83.3%) | `0.004` | `0.727` | 24,767 | 24,667* | 1.004 | **76.79** | [`47bb583b`](../../results/g4_gsm8k_4060/47bb583b37fa480ba195d611c5de8aeb.meta.json) |
| `dLLM HF Reference` | 1.0 | 61/100 (51.2–70.0%) | `1.000` | `0.015` | 21,760 | 21,783 | 0.999 | 55.62 | [`88f78706`](../../results/g4_gsm8k_4060/88f78706fa23495790b8c739be8dc41a.meta.json) |
| `dLLM HF Reference` | 0.9 | 61/100 (51.2–70.0%) | `1.000` | `0.011` | 21,404 | 10,352 | 2.068 | 114.58 | [`8540cac5`](../../results/g2_gsm8k_4060/8540cac57eed4a1eb0298f6582a11043.meta.json) |
| `dLLM HF Reference` | 0.8 | 62/100 (52.2–70.9%) | `1.000` | `0.023` | 20,975 | 8,865 | 2.366 | 131.02 | [`5993675d`](../../results/g4_gsm8k_4060/5993675dacce4e9f82aa901b19fd5cb7.meta.json) |
| `dLLM HF Reference` | 0.7 | 60/100 (50.2–69.1%) | `1.000` | `0.009` | 21,349 | 7,799 | 2.737 | 150.91 | [`4c3ccef4`](../../results/g4_gsm8k_4060/4c3ccef4d4264994a11a9bbe3dbe1439.meta.json) |
| `dLLM G2` (5-op + Packed, no P2) | 0.9 | 59/100 (49.2–68.1%) | `0.688` | `0.007` | 21,003 | 10,226 | 2.054 | 140.64 | [`b91942e0`](../../results/g2_gsm8k_4060/b91942e06ba54bd2ad63b164d6a2777b.meta.json) |
| `dLLM Ours` (5-op + Packed + P2) | 1.0 | **63/100** (53.2–71.8%) | `0.727` | `0.035` | 21,357 | 20,768 | 1.028 | 70.49 | [`bd5cdaf3`](../../results/g4_gsm8k_4060/bd5cdaf34bbc4f3297bce02061d12316.meta.json) |
| `dLLM Ours` (5-op + Packed + P2) | 0.9 | **60/100** (50.2–69.1%) | `1.000` | `0.007` | 21,260 | 9,656 | 2.202 | **149.93** | [`9d094d15`](../../results/g3_gsm8k_4060/9d094d15375c4b769b760bc16143ad00.meta.json) |
| `dLLM Ours` (5-op + Packed + P2) | 0.8 | **63/100** (53.2–71.8%) | `0.727` | `0.035` | 21,216 | 8,283 | 2.561 | **173.90** | [`78f2f985`](../../results/g4_gsm8k_4060/78f2f985d48b4fb8b8d54a48f6642099.meta.json) |
| `dLLM Ours` (5-op + Packed + P2) | 0.7 | **55/100** (45.2–64.4%) | `0.263` | `0.001` | 21,434 | 7,198 | 2.978 | **201.50** | [`7f931319`](../../results/g3_gsm8k_4060/7f93131944c94838b3bdf3105ae8049c.meta.json) |

\*In [`eval/gsm8k.py`](../../eval/gsm8k.py), AR `passes` records post-prefill decode passes (`forward_calls - 1`), while `ms_total` and `End-to-End tok/s` measure full wall clock (prefill + decode). Exact token agreement on AR Reference vs AR Ours is `43/100` (`both right = 71, ours only = 5, ref only = 3`, McNemar `p = 0.727`) — small BF16 rounding perturbations from packed QKV and custom fused kernels flip occasional near-ties without hurting accuracy (`76/100` vs `74/100`).

---

## 5. Cross-GPU Replication & Deferred Hardware Profiling

- **Euler (`NVIDIA RTX 4000 Ada Generation`, 20 GB VRAM, Ada SM 8.9):** Job scripts [`scripts/euler/run_g4_ops.sh`](../../scripts/euler/run_g4_ops.sh), [`scripts/euler/run_g4_grid_gsm8k.sh`](../../scripts/euler/run_g4_grid_gsm8k.sh), [`scripts/euler/run_g4_grid_prose.sh`](../../scripts/euler/run_g4_grid_prose.sh), and [`scripts/euler/run_g4_gsm8k_final.sh`](../../scripts/euler/run_g4_gsm8k_final.sh) are ready under the 45-minute `instruction` Slurm limit; submission steps live in [`scripts/euler/README_g4.md`](../../scripts/euler/README_g4.md).
- **Desktop RTX 3090 (24 GB VRAM, Ampere SM 8.6):** Standalone runner [`scripts/run_3090_g4.sh`](../../scripts/run_3090_g4.sh) and teammate instructions in [`scripts/README_3090.md`](../../scripts/README_3090.md).
- **Deferred `ncu` kernel roofline:** Hardware counters require a machine reboot (`RmProfilingAdminOnly = 0`); once rebooted, [`tools/ncu_kernels.sh`](../../tools/ncu_kernels.sh) collects DRAM/L2 roofline metrics across all 5 custom CUDA kernels into `results/ncu/*.csv`.
