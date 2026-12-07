# Fast-dLLM v2 1.5B vs. Autoregressive Qwen2.5-1.5B on Edge GPUs: Systems, Kernel Optimization, and Workload Characterization

**ECE 759 Final Report** — Batch-1 `bfloat16` Inference on Consumer & Workstation GPUs (`NVIDIA GeForce RTX 4060 Laptop GPU` primary; `RTX 4000 Ada`, `RTX 3090`, and `RTX 3070 Ti Laptop` cross-device checks)

---

## Executive Summary

We built and profiled a static-KV-cache, CUDA-Graph-captured inference engine ([`dllm/engine/`](../../dllm/engine/)) with five custom CUDA operators ([`csrc/`](../../csrc/)), packed Q/K/V projections, behavior-matching early EOS termination (**P1**), and speculative cross-block commit-plus-denoise (**P2**) for batch-1 `bfloat16` decoding of **Fast-dLLM v2 1.5B** (a 32-token block-diffusion LLM) alongside **Qwen2.5-1.5B-Instruct** (**AR**, block size 1) under identical prompts and `512`-token generation budgets.

Following midterm TA feedback from **Chih-Chun Chang** and **Che Chang** ([`docs/PLAN.md`](../PLAN.md)), we grounded every optimization in the physical BF16 weight-streaming floor (`~3.09 GB` of layer weights per forward pass, costing `~13.4–14.0 ms` of cuBLAS GEMM time at `256 GB/s` on RTX 4060 Laptop) and evaluated both engines honestly against Hugging Face `generate()` and CUDA `llama.cpp` (`b1-792fcf4`):

1. **Optimization waterfall (`10 GSM8K prompts`, $\tau = 0.9$, $N = 3$):** Eliminating dynamic KV allocations and shrinking per-pass GPU launches from `1,827` (`17.47 ms` at $L=512$ stock) to **`306` CUDA-Graph-captured kernels/pass** (`14.33 ms` at $L=128$, `13.39 ms` / **`93.3%` cuBLAS GEMMs**) cuts `dLLM` latency from **`17.79 ms/pass` (`115.4 tok/s`, HF Reference)** to **`14.45 ms/pass` (`140.5 tok/s`, G2 5-op + Packed QKV)**. Adding **P2** trims passes `917 → 861` (`14.51 ms/pass`), reaching **`148.5 tok/s` (`1.29×` HF Reference)** on the waterfall slice and **`149.93 tok/s`** across full **GSM8K-100 (`+30.85%` over HF dLLM `114.58 tok/s`)**.
2. **Workload dependence (`GSM8K` vs. `prose`):** At $\tau = 0.9$, parallel block diffusion accepts **`2.156 tok/pass`** (`89.7%` P2 hit rate) on structured **GSM8K** reasoning (**`148.46 tok/s`**, **`1.94×` our AR engine** and **`2.04×` CUDA `llama.cpp` e2e**), but drops to **`1.189 tok/pass`** (`67.0%` P2 hit rate) on **non-math prose** (**`81.77 tok/s`**, only **`+6.3%`** ahead of `AR Ours` `76.93 tok/s`). At greedy-equivalent $\tau = 1.0$, **`AR Ours` (`76.60` / `76.93 tok/s`) beats `dLLM Ours` (`70.55` / `70.01 tok/s`)** on both suites.
3. **CUDA `llama.cpp` calibration & AR parity:** On RTX 4060 Laptop, `llama-bench` BF16 measures **`6169.23 tok/s` prefill** (`pp128`) and **`75.68 tok/s` decode (`tg128`)** (`F16`: `75.20 tok/s`), while real-prompt `llama-cli` achieves **`72.65 tok/s` e2e (`73.63` decode)** on GSM8K and **`72.71 tok/s` e2e (`73.68` decode)** on prose. Our PyTorch + CUDA Graph + custom-kernel **`AR Ours`** matches this hardware roofline at **`76.60–76.93 tok/s`** on grid suites and **`76.79 tok/s`** on GSM8K-100.
4. **Speed vs. accuracy (`GSM8K-100`):** `dLLM Ours` holds statistically indistinguishable accuracy across $\tau \in \{1.0, 0.9, 0.8\}$ (**`63/100`**, **`60/100`**, **`63/100`**, McNemar $p \ge 0.727$ vs `dLLM HF Ref` `61/100`) while scaling **`70.49 → 149.93 → 173.90 tok/s`**, reaching **`201.50 tok/s`** (`55/100`, $p = 0.263$) at $\tau = 0.7$. Meanwhile, `Qwen2.5-1.5B-Instruct` AR occupies a significantly higher reasoning accuracy tier: **`74/100`** (`64.29 tok/s`) on HF Reference and **`76/100`** (**`76.79 tok/s`**, $p = 0.727$ vs AR Ref) on `AR Ours` ($p \le 0.035$ against all dLLM configurations).

---

## 1. Scope Evolution & System Architecture

### 1.1 Midterm Pivot Around the BF16 GEMM Floor
In the original proposal ([`baselines/pilot/`](../../baselines/pilot/)), early CPU/framework launch overhead suggested large headroom over Hugging Face `generate()`. Following guidance from TAs **Chih-Chun Chang** and **Che Chang** ([`docs/PLAN.md`](../PLAN.md)), trace profiling revealed that batch-1 `bfloat16` inference on Qwen2.5/Fast-dLLM 1.5B reads ~`3.09 GB` of linear weights per pass, establishing a `~13–14 ms/pass` cuBLAS bandwidth floor on RTX 4060 Laptop (`8 GB GDDR6`, `256 GB/s` theoretical, `~220–240 GB/s` sustained). We pivoted our deliverables to three crisp research questions:
- **RQ1 (System & Kernel Floor):** How much non-GEMM overhead can CUDA Graphs, custom memory/reduction kernels, and fused QKV projection squeeze out relative to the `13.4 ms` cuBLAS floor?
- **RQ2 (Algorithmic Pass Reduction & Speculation):** Do early EOS stopping (**P1**), cross-block speculative 64-row passes (**P2**), within-block speculation (**P3**), and relaxed commit thresholds (**P4**) preserve exact or statistically equivalent outputs, and where do $M=64$ attention costs erase pass savings?
- **RQ3 (dLLM vs. AR Deployment Trade-offs):** Across reasoning vs. open-ended prose, where does block diffusion actually outperform CUDA-Graph AR and `llama.cpp` on both throughput and GSM8K accuracy?

### 1.2 Static-Cache & CUDA-Graph Engine Design
Both architectures share [`SinglePass`](../../dllm/engine/single_pass.py) and [`Engine`](../../dllm/engine/driver.py):
- **Preallocated static KV buffers:** Avoids Hugging Face `torch.cat` KV reallocations on every step.
- **No bucket graph explosion:** With custom **K2** reading a device-side valid length `q_start + M`, Stage 1's 4 length buckets (`256/512/1024/capacity`) collapse cleanly to **1 graph per pass shape**: `2` captures (`M=32` denoise/commit) in baseline dLLM, **`3` captures** with **P2** (`M=32` denoise, `M=64` fused commit+window-0, `M=32` final commit), and **`1` capture** (`M=1` causal step) in AR ([`docs/report/waterfall.md`](waterfall.md)).
- **Packed Q/K/V weights (`--packed-qkv`):** Merges separate `q_proj`, `k_proj`, `v_proj` linear layers per block (`84 → 28` cuBLAS calls per pass), shaving ~`0.2 ms/pass` (`14.64 → 14.45 ms/pass`).
- **Graph-safe EOS check (`--no-p1` ablation vs. default `early_stop=True`):** [`dllm/engine/eos.py`](../../dllm/engine/eos.py) detects the first generated stop token with no unresolved `MASK` before it on-device, matching `reference_decode.decode` since Stage 1.

---

## 2. Custom CUDA Kernels & Per-Pass Breakdown (RQ1)

![Attention Sweep on RTX 4060 Laptop](attention-sweep-4060.png)

![G2 Engine Optimization Waterfall](waterfall.png)

![Final Optimization Waterfall including P2](final-waterfall.png)

All five custom kernels live under [`csrc/`](../../csrc/), preserve caller-owned in-place buffers and CUDA-Graph capture, and target exact BF16 rounding rules documented in [`docs/INTERFACES.md`](../INTERFACES.md):

| Operator & File | Role in Decode Pass | Key Design Choices | Microbenchmark / Pass Impact |
| --- | --- | --- | --- |
| **K1 Select & Commit** ([`k1_select_commit.cu`](../../csrc/k1_select_commit.cu)) | Shifted softmax confidence (`row max(i-1, 0)`), strict `>` BF16 threshold, leftmost tie force-commit | Shared-memory online max + exp sum across `151,936`-vocab rows with zero temp vocab allocations | `RTX 3090`: `0.1325 → 0.0174 ms` (**`7.6×`**, `139.7 GB/s`); `RTX 4060`: `0.1126 → 0.0840 ms` (`1.34×`) |
| **K2 Block Attention** ([`k2_block_attention.cu`](../../csrc/k2_block_attention.cu)) | GQA (6 Q heads / KV head) causal AR (`M=1`), bidirectional-within-block dLLM (`M=32, 64`), prefill (`M % 32 == 0`) | Shared K/V tiles across 6 query heads + v3 Split-K across KV blocks with combine kernel | `RTX 4060`: `M=1` **`10.2–12.2 µs`** (`L=128..1024`, vs `hf_cat` `26.6–92.2 µs`); `M=32` **`25.6–68.4 µs`** (vs `hf_cat` `31.7–110.6 µs`) |
| **K3 RoPE + KV Write** ([`k3_rope_kv_write.cu`](../../csrc/k3_rope_kv_write.cu)) | Rotate Q & K at device-side positions and write K/V into static cache slots | Vectorized BF16 pairs reading device `q_start`; skips padding/full-cache copies | Waterfall step (`+RoPE+KV`): `16.61 → 16.00 ms/pass` (`-0.61 ms/pass`) |
| **K3 Add + RMSNorm** ([`k3_add_rmsnorm.cu`](../../csrc/k3_add_rmsnorm.cu)) | Fused in-place residual update (`residual += x`) + RMSNorm | Single vectorized pass over hidden dim (`1,536`) without intermediate global writes | Waterfall step (`+Add+RMSNorm`): `15.34 → 14.64 ms/pass` (`-0.70 ms/pass`) |
| **K3 SiLU × Mul** ([`k3_silu_mul.cu`](../../csrc/k3_silu_mul.cu)) | SwiGLU activation over packed `gate_up` projection | Reads packed `[2*D]` buffer and rounds `SiLU(gate)` to BF16 before multiplying `up` | `RTX 3090 M=64`: `0.0102 → 0.0076 ms` (`449.9 GB/s`); fused K1+SiLU cuts `0.31 ms/pass` on RTX 4060 |

Detailed profiler measurements on RTX 4060 Laptop ([`results/profile_engine/`](../../results/profile_engine/)) confirm we are right at the hardware limit:
- **Stage 1 Stock + CUDA Graphs ($L=128$):** `16.735 ms` median (`1,827` kernels/pass: `13.853 ms` `gemm_cublas`, `0.422 ms` `attention`, `2.256 ms` `other` PyTorch/cast/copy kernels). At $L=512$, `17.469 ms` (`14.020 ms` `gemm_cublas`, `2.465 ms` `other`).
- **Final 5 CUDA Ops + Packed QKV ($L=128$):** **`14.326 ms` median** (**`306` kernels/pass**, **6× fewer launches**): `13.389 ms` `gemm_cublas` (**`93.3%`** of `14.352 ms` GPU busy time), `0.680 ms` `attention`, `0.095 ms` `rmsnorm`, `0.088 ms` `silu_mul`, `0.065 ms` `rope_kv`, `0.018 ms` `selection_eos`, `0.023 ms` `other`.

---

## 3. Algorithmic Pass Reduction & Speculation (RQ2)

![P1, P2 Speculative Commit, and M=64 Attention Crossover](p1-p2-p3.png)

### 3.1 P1 (Early EOS Stop), P2 (Cross-Block Commit + Window-0), and P3 (NO-GO)
- **P1 (`early_stop=True` — behavior-matching, not stacked on G2):** HF `reference_decode.decode` and our Stage 1 engine have always exited on the first resolved EOS (`eos_ready`). Comparing default `early_stop=True` against an artificial `--no-p1` ("finish the block and commit") ablation on 10 GSM8K prompts ($\tau=0.9$, $N=3$) confirms this check avoids **`10.6%` wasted passes** (`1,026 → 917`), improving **`125.57 → 140.46 tok/s`** (`+11.9%` vs `--no-p1`, `0%` over G2; [`docs/report/p1-p2-p3.md`](p1-p2-p3.md)).
- **P2 (Speculative 64-row commit + next-block window 0):** Committing block $b$ requires forwarding `[block_b (32) || seed (1), MASK×31 (32)]` together as `M = 64` rows, guessing `seed = logits[31].argmax()` from the last denoise step. On hit (`guess == t0_actual`), window 0 of block $b+1$ is already computed (`-1` forward pass/block); on miss, rollback keeps block $b$'s K/V cache and `t0_actual` **bitwise identical** (`test_p2_step_equivalence_hit_and_miss`).
  - **Hit rates & end-to-end gain (`GSM8K-100`):** Hits **`598/660` (`90.6%`)** at $\tau=0.9$, cutting passes **`10,226 → 9,656` (`-5.57%`)** and boosting **`140.64 → 149.93 tok/s` (`+6.61%` over G2; `+30.85%` over HF dLLM `114.58 tok/s`)**. At $\tau=0.7$, hits **`598/671` (`89.1%`)** and reaches **`201.50 tok/s` (`+8.50%` over G3 no-P2 `185.71 tok/s`)**.
  - **M=64 K2 attention crossover (`M=64` vs `hf_cat` & `M=32`):** In [`results/attention_4060/`](../../results/attention_4060/) and [`results/profile_p2/`](../../results/profile_p2/), K2 with `M=64` slows relative to `hf_cat` at **`L ≥ 512`** (`68.37 µs` vs `67.58 µs` at `L=512`; `123.68 µs` vs `112.99 µs` at `L=1024`), lifting single-pass time (`+0.62 ms` at `L=128`, `+1.50 ms` at `L=512`, `+2.45 ms` at `L=1024`, `+4.35 ms` at `L=2048` where attention reaches `6.70 ms`). For `L ≤ 1,000` (all GSM8K trajectories), pass savings outweigh per-pass cost (`+6.6%` to `+8.5%`); P2 is opt-in via `--p2` (omitting `--p2` reverts to `M=32` commit passes for ultra-long contexts).
  - **Exactness:** Under stock ops on RTX 4060, `p2=True` is bitwise identical to `decode` on `4/5` parity prompts (`gsm0`, `short20`, `exact32`, `aligned64`), diverging at token `44` of `gsm1` because BF16 `M=64` cuBLAS/SDPA accumulation differs slightly from `M=32`. With non-bit-exact custom ops + packed QKV, `57/100` GSM8K-100 prompts stay bitwise identical to G2 (`60/100` vs `59/100` accuracy, McNemar $p=1.000$).
- **P3 (Within-block speculative window — NO-GO):** Offline trace replay ([`docs/report/hit-rates.md`](hit-rates.md), [`results/hit_rates/`](../../results/hit_rates/)) showed P3 rules hit at most **`35.5%`** (applicable on `56.1%` of passes at $\tau=0.7$), and supporting two competing draft hypotheses requires an isolated two-branch attention mask unsupported by the `M=64` contract. Combined with the `M=64` latency penalty (`+0.62..+4.35 ms`), expected net gain was zero or negative.

### 3.2 Experimental P4 Approximate Commit Rules (Off by Default)
On Euler (`NVIDIA RTX 4000 Ada`), Ayesha evaluated P4 confidence relaxations on top of HF dLLM (`τ=0.9`: `61/100`, `132.35 tok/s`; [`docs/report/accuracy.md`](accuracy.md)):
- **`stable_guess > 0.8`:** **`65/100`**, `148.77 tok/s` (`+12.4%` vs Ref `0.9` with no accuracy loss)
- **`look_ahead > 0.9`:** **`62/100`**, `150.93 tok/s` (`+14.0%`)
- **`stable_guess > 0.5`:** drops sharply to **`45/100`** (`180.32 tok/s`), proving aggressive approximate commits degrade mathematical reasoning and must remain opt-in.

---

## 4. Benchmark Grid, `llama.cpp` Calibration & Speed–Accuracy Frontier (RQ3)

![dLLM vs AR Throughput Grid across GSM8K and Prose](grid-4060.png)

### 4.1 Why Domain Dictates Parallelism (`GSM8K` vs. `Prose`)
Full results live in [`docs/report/g4-grid.md`](g4-grid.md) and [`results/grid_4060/summary.json`](../../results/grid_4060/summary.json) (`10` prompts/suite, `N=3` fresh subprocesses under `AC=true`, `performance`):
- **AR keeps deterministic `1.000 tok/pass` regardless of domain:** `AR Ours` runs **`76.60 tok/s` (`13.055 ms/pass`)** on GSM8K and **`76.93 tok/s` (`12.998 ms/pass`)** on prose, beating `AR HF Ref` (`63.41` / `63.74 tok/s`, `-17.2%` latency) and matching CUDA `llama.cpp` (`b1-792fcf4`: `llama-bench` BF16 `tg128 = 75.68 tok/s`; `llama-cli` real prompts `72.65` / `72.71 tok/s` e2e and `73.63` / `73.68 tok/s` decode).
- **dLLM thrives on formatted reasoning, stalls on open-ended prose:** At $\tau = 0.9$, `dLLM Ours` reaches **`148.46 tok/s` (`2.156 tok/pass`)** on GSM8K (**`1.94×` `AR Ours`**) because algebraic boilerplate (`"<<...=>>"`, `"Therefore"`, step prefixes) has sharp local certainty. On [`eval/prose_prompts.jsonl`](../../eval/prose_prompts.jsonl), token entropy lowers acceptance to **`1.189 tok/pass`** (**`81.77 tok/s`**, merely `+6.3%` over `AR Ours`) and expands average output length (`3,753` vs `2,742` AR tokens), canceling wall-clock advantage unless $\tau$ drops to `0.7` (`98.03 tok/s`, `1.424 tok/pass`). At greedy $\tau=1.0$, `AR Ours` outperforms `dLLM Ours` on **both** GSM8K (`76.60` vs `70.55 tok/s`) and prose (`76.93` vs `70.01 tok/s`).

### 4.2 GSM8K-100 Speed vs. Accuracy Pareto Frontier

![Speed vs Accuracy Pareto Frontier](speed-vs-accuracy-4060.png)

Across all 100 hand-verified GSM8K problems on RTX 4060 Laptop ([`results/g4_gsm8k_4060/`](../../results/g4_gsm8k_4060/), [`results/g3_gsm8k_4060/`](../../results/g3_gsm8k_4060/), [`results/g2_gsm8k_4060/`](../../results/g2_gsm8k_4060/)):

| Setting (`RTX 4060 Laptop, BF16`) | $\tau$ | Acc (95% Wilson CI) | tok/pass | End-to-End tok/s | Notes |
| --- | ---: | --- | ---: | ---: | --- |
| `AR HF Reference` | — | **74/100** (64.6–81.6%) | 1.004 | 64.29 | Baseline AR |
| **`AR Ours` (All Ops + Packed QKV)** | — | **76/100** (66.8–83.3%) | 1.004 | **76.79** | `+19.4%` vs HF AR; McNemar $p=0.727$ vs AR Ref |
| `dLLM HF Reference` | 1.0 → 0.7 | 61 / 61 / 62 / 60 | 1.00 → 2.74 | 55.62 → 150.91 | Baseline block diffusion |
| `dLLM Ours` (5-Op + Packed + P2) | 1.0 | **63/100** (53.2–71.8%) | 1.028 | 70.49 | Slower than `AR Ours` (`76.79`) |
| `dLLM Ours` (5-Op + Packed + P2) | 0.9 | **60/100** (50.2–69.1%) | 2.202 | **149.93** | `+30.85%` vs HF dLLM `0.9`; McNemar $p=1.000$ |
| `dLLM Ours` (5-Op + Packed + P2) | 0.8 | **63/100** (53.2–71.8%) | 2.561 | **173.90** | Best accuracy-preserving speed (`p=0.727` vs Ref `0.9`) |
| `dLLM Ours` (5-Op + Packed + P2) | 0.7 | **55/100** (45.2–64.4%) | 2.978 | **201.50** | Peak dLLM speed (`p=0.263` vs Ref `0.9`) |

---

## 5. Cross-GPU Observations & Open Items

- **Euler `NVIDIA RTX 4000 Ada Generation` (earlier M2/Stage 1 & HF runs):** HF Ref `AR` scored `79/100` (`72.89 tok/s`) vs HF `dLLM` $\tau=0.9$ `61/100` (`132.35 tok/s`); 3-op CUDA-Graph AR reached `87.20 tok/s` (`80/100`) and 3-op dLLM reached `159.81 tok/s` (`58/100`, [`results/gsm8k_engine/`](../../results/gsm8k_engine/)). Final 5-op + Packed + P2 + Grid Euler jobs are ready in [`scripts/euler/run_g4_*.sh`](../../scripts/euler/README_g4.md) (within the 45-minute `instruction` Slurm cap).
- **Desktop `RTX 3090` (Ampere SM 8.6, 24 GB VRAM):** Microbenchmarks in [`results/selection/`](../../results/selection/) measured `7.6×` speedup on `K1 SelectCommit` (`0.1325 → 0.0174 ms`) and `449.9 GB/s` on `SiLU*Mul`; full G4 cross-GPU replication script is packaged in [`scripts/run_3090_g4.sh`](../../scripts/run_3090_g4.sh) (see [`scripts/README_3090.md`](../../scripts/README_3090.md)).
- **Deferred `ncu` kernel roofline:** Hardware performance counters on the RTX 4060 host remain gated until reboot (`RmProfilingAdminOnly = 1`); once enabled, running [`tools/ncu_kernels.sh`](../../tools/ncu_kernels.sh) produces `results/ncu/*.csv` directly.
- **Verification suite:** `CUDA_HOME=/opt/cuda uv run --locked pytest -q -rs` passes **`272 passed in 110.83s` (`0 failed, 0 skipped`)** on `main` (`0b7e23b`), spanning CPU unit tests, 27 saved real-model golden fixtures, non-contiguous stride checks, BF16 rounding parity, and live CUDA-Graph vs. eager equivalence.

---

## 6. Team Credits & Work-Slice Ownership

Derived directly from [`docs/specs/README.md`](../specs/README.md) and commit history across the repository:

| Team Member | Work Slice & Primary Responsibilities | Key Deliverables & Files |
| --- | --- | --- |
| **Sparsh Mishra** | **Slice 1 — Static-Cache Engine, CUDA Graphs, P1/P2, Profiling & Integration (`G1–G5`)** | [`dllm/engine/{driver.py,single_pass.py,eos.py}`](../../dllm/engine/driver.py), [`tools/{profile_engine.py,check_step_parity.py,ncu_kernels.sh}`](../../tools/profile_engine.py), [`bench/{bench_generate.py,run_waterfall.py,run_grid.py,run_llamacpp.py}`](../../bench/run_grid.py), [`docs/report/{waterfall,p1-p2-p3,g4-grid,final-report,slides-outline}.md`](waterfall.md) |
| **Munasib Ilham** | **Slice 2 — Block Attention & RoPE + KV Cache Kernels** | [`csrc/k2_block_attention.cu`](../../csrc/k2_block_attention.cu) (shared KV tiles, v3 Split-K + combine, `M=1/32/64`/prefill), [`csrc/k3_rope_kv_write.cu`](../../csrc/k3_rope_kv_write.cu) (bucket-sliced cos/sin & device offset write), [`results/attention/`](../../results/attention/) |
| **M Sadman Sakib** | **Slice 3 — Token Selection & Fused Elementwise/Norm Kernels** | [`csrc/k1_select_commit.cu`](../../csrc/k1_select_commit.cu) (online top-conf & BF16 strict threshold), [`csrc/k3_add_rmsnorm.cu`](../../csrc/k3_add_rmsnorm.cu), [`csrc/k3_silu_mul.cu`](../../csrc/k3_silu_mul.cu), 4-stage vs. fused selection profiling on RTX 3090 ([`docs/report/selection-profile.md`](selection-profile.md)) |
| **Ayesha Shafique (`Aisha630`)** | **Slice 4 — GSM8K Accuracy Harness, Trace Hit-Rates & Commit Rules** | [`eval/{gsm8k.py,analyze.py,hand_grades.jsonl}`](../../eval/gsm8k.py), [`dllm/{hand_grades.py,trace.py}`](../../dllm/trace.py), [`tools/dump_traces.py`](../../tools/dump_traces.py), P2/P3 trace go/no-go & P4 rules ([`docs/report/{accuracy.md,hit-rates.md}`](accuracy.md)), Euler HF GSM8K sweeps ([`results/gsm8k/`](../../results/gsm8k/)) |

---

## Companion Reports & Artifacts
- [G2 Optimization Waterfall & Op Breakdown](waterfall.md) | [Attention Sweep (`attention-sweep-4060.png`)](attention-sweep-4060.png)
- [Selection & Fusion Microbenchmark Profile](selection-profile.md) | [Milestone 2 Engine Integration](integration-m2.md)
- [P2/P3 Trace Hit-Rate Analysis](hit-rates.md) | [Accuracy & P4 Commit Rules](accuracy.md)
- [G3 P1/P2/P3 Ablation & M=64 Crossover](p1-p2-p3.md) | [G4 Benchmark Grid, `llama.cpp` & Pareto](g4-grid.md)
- [Presentation Slides Outline](slides-outline.md)
