# G2 Engine Integration, Waterfall, and Kernel Mix Verification

## Summary

Integrating all five CUDA kernels (`k1_select_commit`, `k2_block_attention` v3, `k3_rope_kv_write`, `k3_silu_mul`, `k3_add_rmsnorm`), dropping the 256-token length buckets when K2 is active, and packing Q/K/V into one linear projection lowers batch-one Fast-dLLM v2 1.5B pass latency on the RTX 4060 Laptop from **17.79 ms/pass** (Hugging Face reference, `115.4 tok/s`) to **14.45 ms/pass** (`140.5 tok/s` across 10 fixed GSM8K-100 prompts, 3 fresh-process repeats per bar), beating the [plan's](../PLAN.md) **14.5 ms/pass** target.

- **Single-pass ceiling:** At context `L = 128`, the final configuration (`all 5 ops + packed_qkv`) runs in **14.326 ms** CUDA-event median (`14.352 ms` GPU busy), cuts kernels per pass from **1,827** (stage-1 stock) to **306** (`5.97×` fewer), reduces `other` overhead from `2.256 ms` to `0.023 ms`, and puts **13.389 ms (93.3%)** of GPU busy time in cuBLAS GEMMs — right at the `13.57 ms` `M = 32` cuBLAS floor reported in the [reference profile](../research/reference-profile.md).
- **Bucket drop trade-off:** Dropping length buckets when K2 is on cuts CUDA Graph captures from **6** to **2** (and avoids up to 32 captures across `capacity = 4096`) at a `+0.11–0.12 ms/pass` cost (`15.23 → 15.34 ms/pass` at capacity `1024`; `15.24 → 15.36 ms/pass` at capacity `4096`).
- **Context-length scaling (`M = 64` note for G3):** K2 v3+graph outperforms `hf_cat+graph` at every `L ∈ {128..4096}` for `M = 1` and `M = 32` (`0.2386 vs 0.3776 ms/layer` at `M = 32, L = 4096`). At `M = 64`, K2 v3+graph wins at `L = 128` (`0.0265 vs 0.0317`) and `L = 256` (`0.0409 vs 0.0440`) and crosses over above `hf_cat+graph` at `L ≥ 512` (`0.0684 vs 0.0676` at `512` up to `0.4595 vs 0.3922` at `4096`).
- **Final backend mix (`add_rmsnorm` + `packed_qkv`):** Keeping **both** `add_rmsnorm` (`-0.70 ms/pass`) and `packed_qkv` (`-0.19 ms/pass`) passes all step-level parity checks and shows no significant GSM8K-100 accuracy difference vs HF reference (`59/100` vs `61/100`, McNemar `p = 0.688`, `14.60 ms/pass`, `140.64 tok/s`).

## Method and Telemetry

All measurements ran sequentially on one unloaded **NVIDIA GeForce RTX 4060 Laptop GPU** (driver `620.85.02`, PyTorch `2.14.1+cu130`, commit `7e662fb`), plugged into AC mains (`ac_online: true`), locked to `power_profile: "performance"`, warmed up before capture/timing, and logged through `dllm.results.ResultWriter`. Recorded boost clocks stayed in `2505–2520 MHz` SM and `8001 MHz` memory across every run. End-to-end times divide summed wall time (including prefill) by total passes; token counts run through the first stop token.

## Ablation Waterfall (`capacity = 1024`, N = 3)

Measured via [`bench/run_waterfall.py`](../../bench/run_waterfall.py) (`10` fixed GSM8K-100 prompts, `max_new_tokens = 512`, `τ = 0.9`, 3 fresh processes per bar).

| Stage | N | Median ms/pass | Spread (min–max) | Median tok/s | Passes | Captures | Bucket | Clocks (SM/Mem) | Sidecar |
|---|---:|---:|---|---:|---:|---:|---:|---|---|
| Reference (HF) | 3 | 17.79 | 17.76–17.90 | 115.4 | 918 | — | — | 2520/8001 MHz | [`ded56267`](../../results/waterfall/ded56267a1d24c27b7dc4690bb5d7333.jsonl), [`b5aa20f6`](../../results/waterfall/b5aa20f68089468ca10638ab3c2c28b5.jsonl), [`746a7ce6`](../../results/waterfall/746a7ce6b01f41519e96f3ea039cd83d.jsonl) |
| Stage-1 Graphs (stock) | 3 | 16.92 | 16.92–16.94 | 121.3 | 918 | 6 | 256 | 2520/8001 MHz | [`2ed91a4e`](../../results/waterfall/2ed91a4e6add40b582c1171f8d873394.jsonl), [`63f11fd1`](../../results/waterfall/63f11fd1c2b74c76af49ffbc379b71d8.jsonl), [`e715260c`](../../results/waterfall/e715260cf68c47a19963fb20d437d84a.jsonl) |
| + K1 + SiLU·mul | 3 | 16.61 | 16.60–16.71 | 123.6 | 918 | 6 | 256 | 2520/8001 MHz | [`b7d5ffd1`](../../results/waterfall/b7d5ffd10d334735a7cd1d7c0d7eafd7.jsonl), [`a5e3a158`](../../results/waterfall/a5e3a15838df49e98863c6e357438c5d.jsonl), [`b0b94da8`](../../results/waterfall/b0b94da80e264dbd88fe3c056d52b3b0.jsonl) |
| + RoPE/KV write | 3 | 16.00 | 16.00–16.00 | 128.3 | 918 | 6 | 256 | 2520/8001 MHz | [`6b328e32`](../../results/waterfall/6b328e3214e7462e9f235880b557c21d.jsonl), [`3f222e43`](../../results/waterfall/3f222e43302d45a388eb237948c1f7b9.jsonl), [`d12147d7`](../../results/waterfall/d12147d702764f7dbabd87a3dc3f274a.jsonl) |
| + K2 v3 (bucket 256) | 3 | 15.23 | 15.22–15.23 | 132.9 | 929 | 6 | 256 | 2520/8001 MHz | [`d023d2a4`](../../results/waterfall/d023d2a4bd074fba9fce42f8b9a56927.jsonl), [`4e5f3313`](../../results/waterfall/4e5f3313d49a49aaa564bdc70623fe73.jsonl), [`63d0af05`](../../results/waterfall/63d0af05537b4d65a208acef9723c344.jsonl) |
| + K2 v3 (no buckets) | 3 | 15.34 | 15.34–15.34 | 131.9 | 929 | 2 | 1024 | 2520/8001 MHz | [`24ac15b0`](../../results/waterfall/24ac15b0043043bf918b4b9decc45093.jsonl), [`bd227a0a`](../../results/waterfall/bd227a0adbd942cab01c2f05d2cf48c5.jsonl), [`213f6302`](../../results/waterfall/213f6302d6d94a1da8268d0377026b0f.jsonl) |
| + `add_rmsnorm` (all 5 ops) | 3 | 14.64 | 14.64–14.64 | 135.6 | 939 | 2 | 1024 | 2520/8001 MHz | [`10f04432`](../../results/waterfall/10f04432188a428bbe84b1240268fcf4.jsonl), [`ac4ce40e`](../../results/waterfall/ac4ce40e76ad480e98a598670bcfc430.jsonl), [`4a8c9f77`](../../results/waterfall/4a8c9f779fc84c51885dcec927ab80f1.jsonl) |
| + packed QKV | 3 | **14.45** | 14.44–14.45 | **140.5** | 917 | 2 | 1024 | 2520/8001 MHz | [`73f46808`](../../results/waterfall/73f46808d4824f028156ca7fe5a46a06.jsonl), [`55cf0e6b`](../../results/waterfall/55cf0e6b81c04ef6914306ed51c37c2d.jsonl), [`1822ab95`](../../results/waterfall/1822ab95ba7244889e5a8730496b028f.jsonl) |

![Ablation waterfall on RTX 4060 Laptop](waterfall.png)

### Bucket-Drop Trade-Off (`capacity = 4096`, N = 3)

Even though [`k2_block_attention.cu`](../../csrc/k2_block_attention.cu) returns early for chunks past `tile_end`, it allocates `o_part`/`m_part`/`l_part` and sizes the launch grid `ceil(k_cache.size(1) / 64)` from the passed cache capacity (`k_cache.size(1)`). Dropping the 256-token length buckets cuts graph captures (`6 → 2` here; up to `32 → 2` when filling all 4096 tokens) and removes bucket-transition graph warmups at a fixed cost of `+0.11–0.12 ms/pass`:

| Stage (`capacity = 4096`) | N | Median ms/pass | Spread (min–max) | Median tok/s | Passes | Captures | Bucket | Clocks (SM/Mem) | Sidecar |
|---|---:|---:|---|---:|---:|---:|---:|---|---|
| + K2 v3 (bucket 256) | 3 | 15.24 | 15.23–15.24 | 132.8 | 929 | 6 | 256 | 2505/8001 MHz | [`bbadcc87`](../../results/bucket_ablation/bbadcc87ceae4a7681b9d64f155a3021.jsonl), [`9911a69d`](../../results/bucket_ablation/9911a69de57740f4ab9b65cb4a691810.jsonl), [`fbaf20e0`](../../results/bucket_ablation/fbaf20e058fb4a49aa3f77de05801e16.jsonl) |
| + K2 v3 (no buckets) | 3 | 15.36 | 15.36–15.37 | 131.7 | 929 | 2 | 4096 | 2520/8001 MHz | [`05c8f7cc`](../../results/bucket_ablation/05c8f7cc79084fedae1b65a937519210.jsonl), [`9f38e3c6`](../../results/bucket_ablation/9f38e3c6f44a4be2b6dfea1654eacee7.jsonl), [`de84e04c`](../../results/bucket_ablation/de84e04c482a4793bb75287970f0f0d8.jsonl) |

## K2 v3 Context-Length Sweep (`results/attention_4060/`)

Per-layer CUDA-event medians (ms/layer inside CUDA Graph replay, `capacity = 4096`, `block_size = 32`) from [`bench/bench_op.py`](../../bench/bench_op.py) (`L ∈ {128, 256, 512, 1024, 2048, 4096}`, `M ∈ {1, 32, 64}`):

| M | Implementation | L = 128 | L = 256 | L = 512 | L = 1024 | L = 2048 | L = 4096 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `ours+graph` | 0.0102 | 0.0102 | 0.0113 | 0.0122 | 0.0188 | 0.0297 |
| 1 | `hf_cat+graph` | 0.0266 | 0.0358 | 0.0553 | 0.0922 | 0.1652 | 0.3113 |
| 1 | `sdpa_nomask+graph` | 0.0113 | 0.0102 | 0.0162 | 0.0236 | 0.0379 | 0.0679 |
| 1 | `torch_full_capacity_reference+graph` | 0.3082 | 0.3082 | 0.3082 | 0.3082 | 0.3082 | 0.3081 |
| 32 | `ours+graph` | 0.0256 | 0.0256 | 0.0399 | 0.0684 | 0.1237 | 0.2386 |
| 32 | `hf_cat+graph` | 0.0317 | 0.0440 | 0.0655 | 0.1106 | 0.1986 | 0.3776 |
| 32 | `sdpa_nomask+graph` | 0.0113 | 0.0112 | 0.0174 | 0.0246 | 0.0398 | 0.0694 |
| 32 | `torch_full_capacity_reference+graph` | 0.3235 | 0.3236 | 0.3236 | 0.3236 | 0.3246 | 0.3254 |
| 64 | `ours+graph` | 0.0265 | 0.0409 | 0.0684 | 0.1237 | 0.2365 | 0.4595 |
| 64 | `hf_cat+graph` | 0.0317 | 0.0440 | 0.0676 | 0.1130 | 0.2047 | 0.3922 |
| 64 | `sdpa_nomask+graph` | 0.0122 | 0.0123 | 0.0193 | 0.0266 | 0.0410 | 0.0714 |
| 64 | `torch_full_capacity_reference+graph` | 0.3387 | 0.3379 | 0.3387 | 0.3379 | 0.3389 | 0.3399 |

![K2 attention sweep on RTX 4060 Laptop](attention-sweep-4060.png)

At `M = 1` and `M = 32`, `ours+graph` stays below `hf_cat+graph` across the full `128–4096` sweep (`0.2386 vs 0.3776 ms/layer` at `M = 32, L = 4096` — saving `~3.89 ms` across 28 layers). At `M = 64` (used by G3 P2's fused commit-denoise pass), K2's split-K partial writes/reductions cross `hf_cat+graph` near `L = 512` (`0.0684 vs 0.0676` at `512`, `0.4595 vs 0.3922` at `4096`), so G3 must measure full-pass `M = 64` overhead `c(L)` across `L` directly rather than assuming a constant GEMM-only `2.2%` penalty.

## Single-Pass `torch.profiler` Breakdown (`results/profile_engine/`)

Measured inside CUDA Graph replay via [`tools/profile_engine.py`](../../tools/profile_engine.py) (`capacity = 1024`, `M = 32`, `2520/8001 MHz`). Note that when K2 is active (`ours`), dropping buckets sets `attention_length = 1024` rather than `256`/`512`:

| Configuration | L | Attn len | Packed QKV | Median ms | GPU busy (ms) | Wall (ms) | Kernels | `gemm_cublas` | `attention` | `rmsnorm` | `silu_mul` | `rope_kv` | `selection_eos` | `other` | Sidecar |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Stock | 128 | 256 | no | 16.735 | 16.900 | 17.304 | 1,827 | 13.853 | 0.422 | 0.054 | 0.134 | 0.100 | 0.086 | 2.256 | [`4a7f25c9`](../../results/profile_engine/4a7f25c9b9af4cdf979660b81de487fd.jsonl) |
| All 5 ops | 128 | 1024 | no | 14.533 | 14.561 | 14.779 | 418 | 13.600 | 0.679 | 0.095 | 0.087 | 0.065 | 0.018 | 0.023 | [`0d9345b8`](../../results/profile_engine/0d9345b811f74db7baf534b8c27f8d25.jsonl) |
| All 5 ops + packed QKV | 128 | 1024 | yes | **14.326** | **14.352** | **14.555** | **306** | **13.389** | 0.680 | 0.095 | 0.088 | 0.065 | 0.018 | 0.023 | [`f22782db`](../../results/profile_engine/f22782db262e4d008da1d9ae080628e4.jsonl) |
| Stock | 512 | 512 | no | 17.469 | 17.640 | 18.084 | 1,827 | 14.020 | 0.785 | 0.055 | 0.134 | 0.101 | 0.086 | 2.465 | [`67607ff4`](../../results/profile_engine/67607ff48aa8487bac5db9ffccb08792.jsonl) |
| All 5 ops | 512 | 1024 | no | 15.083 | 15.111 | 15.328 | 418 | 13.705 | 1.123 | 0.095 | 0.088 | 0.065 | 0.018 | 0.023 | [`f8fbe449`](../../results/profile_engine/f8fbe4495daa42f892ef648fadbec77d.jsonl) |

Packing QKV eliminates `28 × 2 = 56` extra GEMMs and their supporting index/shape launches (`418 → 306` kernels/pass, `-0.207 ms` event median at `L = 128`). Fused ops (`add_rmsnorm`, `silu_mul`, `rope_kv_write`, `select_commit`) collapse `other` casts/copies/residual ops from `2.256 ms` to `0.023 ms`.

## Correctness and Final Backend Mix Decision

### Step-Level Parity Probe (`results/step_parity/`)

Run with [`tools/check_step_parity.py`](../../tools/check_step_parity.py) (all 4 runs exited `0`, confirming `stale_slots.bitwise_equal = True` and `eager_vs_graph.tokens_equal = True`):

- **`add_rmsnorm` only (`dllm`)** ([`ce45f467`](../../results/step_parity/ce45f467c8894802a1f2569fa4d25312.jsonl)): all 57 layer norm calls pass with `min_ulp_frac = 0.999959` (`layer21.input = 0.999959`, 56/57 calls at `1.0`) and `residual_exact = True`. Full-pass logits match `7/7` window top-1 tokens (`logits_max_abs_diff = 0.3125`). First divergence is pass `15`, slot `17`: stock confidence `0.8984375` (`== tau_bf16`) vs `add_rmsnorm` `0.90234375` on the same token guess `400` (`replay_reproduces = True`). Eager vs graph match across `68` passes.
- **`block_attention` only (`dllm`)** ([`f2753cdf`](../../results/step_parity/f2753cdfc67a44b78979d55a0e101739.jsonl)): across 28 layers, `max_abs_err_vs_fp32 = 0.03092` (`<=` stock BF16 PyTorch SDPA `0.03916`); `7/7` window top-1 tokens match; stale slots bitwise identical; first divergence at pass `15`, slot `17` (`0.8984375` vs `0.90234375`, `replay_reproduces = True`); eager vs graph match (`68` passes).
- **All 5 ops (`dllm`)** ([`85d6a0fc`](../../results/step_parity/85d6a0fc25464e2fbf530a3976e559d8.jsonl)): preserves `add_rmsnorm` (`57/57`, `min_ulp_frac = 0.999959`, `residual_exact = True`) and `block_attention` (`0.03092 <= 0.03916`), `7/7` window top-1 match, stale slots bitwise equal, first divergence at pass `15`, slot `17` (`0.8984375` vs `0.89453125`), eager vs graph match (`68` passes).
- **All 5 ops (`ar`)** ([`db800e7a`](../../results/step_parity/db800e7ad9a94a149e6f06790544c752.jsonl)): `add_rmsnorm` `57/57` at `min_ulp_frac = 1.0`, `residual_exact = True`; `block_attention` `max_abs_err_vs_fp32 = 0.03018` (`==` stock `0.03018`, `max_bf16_ulp_vs_fp32 = 5.0`); stale slots bitwise equal; first divergence at pass `35` where top-2 logits are separated by `0.0` (stock) vs `1.0` BF16 ULP (`576` vs `715`); eager vs graph match (`127` passes).

### GSM8K-100 Paired Grade Agreement (`results/g2_gsm8k_4060/`)

Run via [`eval/gsm8k.py`](../../eval/gsm8k.py) (`τ = 0.9`, `max_new_tokens = 512`, `ac_online = true`, `power_profile = "performance"`), paired against the HF reference via [`eval/analyze.py`](../../eval/analyze.py) `--compare-engine`:

| Setting | Packed QKV | Accuracy (95% Wilson) | Exact tokens | Paired (both / only-eng / only-ref / neither) | McNemar p | Passes | Tokens | Secs | ms/pass | tok/s | Clocks | Sidecar |
|---|:---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| HF Reference | — | 61/100 (51%–70%) | 100/100 | (61, 0, 0, 39) | 1.000 | 10,352 | 21,404 | 186.81 | 18.05 | 114.58 | 2520/8001 | [`8540cac5`](../../results/g2_gsm8k_4060/8540cac57eed4a1eb0298f6582a11043.jsonl) |
| `add_rmsnorm` only | no | 61/100 (51%–70%) | 50/100 | (59, 2, 2, 37) | 1.000 | 10,305 | 21,481 | 170.10 | 16.51 | 126.29 | 2505/8001 | [`dc373328`](../../results/g2_gsm8k_4060/dc373328527846bdaa698cd9bf10c8e4.jsonl) |
| 4 ops (no `add_rmsnorm`) | no | 57/100 (47%–66%) | 44/100 | (57, 0, 4, 39) | 0.125 | 10,185 | 21,025 | 158.06 | 15.52 | 133.02 | 2520/8001 | [`d7f51530`](../../results/g2_gsm8k_4060/d7f5153026b74b88b43eec66c11709ce.jsonl) |
| All 5 ops | no | 58/100 (48%–67%) | 43/100 | (53, 5, 8, 34) | 0.581 | 10,224 | 20,927 | 151.86 | 14.85 | 137.80 | 2505/8001 | [`f6e7d82e`](../../results/g2_gsm8k_4060/f6e7d82edc0441bcbed3154c3a7bd320.jsonl) |
| **All 5 ops + packed QKV** | **yes** | **59/100 (49%–68%)** | **44/100** | **(57, 2, 4, 37)** | **0.688** | **10,226** | **21,003** | **149.34** | **14.60** | **140.64** | **2520/8001** | [`b91942e0`](../../results/g2_gsm8k_4060/b91942e06ba54bd2ad63b164d6a2777b.jsonl) |

Paired counts `(both_right, only_engine_right, only_ref_right, both_wrong)` come from `eval/analyze.py --compare-engine` (e.g., for **All 5 ops + packed QKV**, `57 + 2 = 59` engine right vs `57 + 4 = 61` reference right, 6 discordant problems `2` vs `4`, exact McNemar `p = 0.688`). Across all configurations, accuracy shifts are within sampling noise (`p ≥ 0.125`). **Verdict:** retain both `add_rmsnorm` (`-0.70 ms/pass` in the waterfall) and `packed_qkv` (`-0.19 ms/pass` in the waterfall, `+2.84 tok/s` on GSM8K-100) in the final G2 engine configuration.

## Deferred Post-Reboot Task (`ncu` Kernel Roofline Profiling)

Nsight Compute (`ncu` 2026.4) could not collect hardware performance counters during G2 because `/proc/driver/nvidia/params` still reports `RmProfilingAdminOnly: 1` (the `modprobe` setting requires a host reboot to take effect).

Once the machine has been rebooted with `RmProfilingAdminOnly: 0`, run the ready-to-run script [`tools/ncu_kernels.sh`](../../tools/ncu_kernels.sh) from the repository root (on AC mains in the `performance` power profile):

```bash
tools/ncu_kernels.sh
```

That single script compiles the CUDA extension if needed, captures `--set full` reports into gitignored `artifacts/ncu/<kernel>.ncu-rep`, and exports CSV roofline metric tables for all five kernels (`k2_block_attention`, `k1_select_commit`, `k3_rope_kv_write`, `k3_add_rmsnorm`, `k3_silu_mul`) to `results/ncu/<kernel>.csv`.
