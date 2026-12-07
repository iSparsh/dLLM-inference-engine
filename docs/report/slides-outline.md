# ECE 759 Final Presentation Slides Outline

Target duration: **~12–15 minutes** (~14 slides, structured with **3 slides per slice owner** plus framing and synthesis). Every number and chart below comes directly from committed measurements in [`docs/report/final-report.md`](final-report.md).

---

## Slide 1 — Problem, Motivation & Midterm Scope Pivot *(All / Sparsh Mishra)*
- **Title:** *Fast-dLLM v2 1.5B vs. Autoregressive Qwen2.5-1.5B on Edge GPUs*
- **Core question:** Block-diffusion LLMs promise parallel multi-token generation, whereas AR generates 1 token/pass. Where does dLLM actually win on an 8 GB edge GPU (`RTX 4060 Laptop`)?
- **Hardware reality & TA feedback pivot (Chih-Chun Chang, Che Chang):**
  - Batch-1 `bfloat16` reads `~3.09 GB` of weights per pass → `~13.4–14.0 ms/pass` cuBLAS bandwidth floor on RTX 4060.
  - Because `93%` of GPU time is cuBLAS GEMM, systems work targets launching cleanly against that floor (`1,827 → 306` kernels/pass) and honestly mapping **pass count × latency × accuracy × workload domain** against CUDA `llama.cpp` and `AR`.

---

## Slice 1 — Engine, Static KV Cache, CUDA Graphs & P1/P2 *(Sparsh Mishra, 3 slides)*

### Slide 2 — Static KV Cache, Bucket Collapse & CUDA Graphs
- **Architecture:** `SinglePass` preallocates static K/V buffers (`capacity = 1024`) and reads device-side `q_start`; no dynamic HF `torch.cat` allocations.
- **Graph capture collapse:** Stock attention walked full capacity unless bucketed (`6` graphs); integrating K2 (`q_start + M`) drops buckets to **1 graph per pass kind** (`2` captures for dLLM, `3` for P2, `1` for AR).
- **Packed Q/K/V (`packed_qkv=True`):** Fuses `q/k/v_proj` into one linear per layer (`84 → 28` GEMMs/pass), cutting `0.20 ms/pass` (`14.64 → 14.45 ms`).
- **Visual:** Left panel of [`final-waterfall.png`](final-waterfall.png).

### Slide 3 — Optimization Waterfall & Per-Pass Profiler Floor
- **Kernel count reduction (`torch.profiler`, $L=128$):** `1,827` kernels/pass (`16.74 ms`, `2.26 ms` Launch/PyTorch overhead) → **`306` kernels/pass (`14.33 ms`)** with all 5 CUDA ops + Packed QKV.
- **cuBLAS share:** GEMMs consume `13.39 ms` = **`93.3%`** of `14.35 ms` busy time; all non-GEMM ops combined are `0.95 ms`.
- **10-prompt GSM8K waterfall ($\tau = 0.9$):** `17.79 ms` (`115.4 tok/s`, HF Ref) → `16.92 ms` (Stage 1) → `14.45 ms` (`140.5 tok/s`, G2 5-op + Packed) → **`14.51 ms` (`148.5 tok/s`, G4 + P2, `1.29×`)**.
- **Visual:** Dual-panel [`final-waterfall.png`](final-waterfall.png).

### Slide 4 — P1 Early Exit & P2 Cross-Block Speculation (`64-Row Pass`)
- **P1 (`early_stop=True`):** Behavior-matching parity with HF `reference_decode.decode` active since Stage 1 (avoids `10.6%` wasted tail passes vs `--no-p1`; `0%` stacked gain over G2).
- **P2 mechanism & safety:** Bundles `[commit block_b (32) || seed guess + 31 MASKs (32)]` into `M=64`; on wrong guess, rollback leaves block `b` K/V cache and `t0_actual` **bitwise identical** (`test_p2_step_equivalence_hit_and_miss`).
- **Measured P2 payoff (`GSM8K-100`):** `90.6%` hit rate (`598/660`) at $\tau=0.9$ lifts **`140.64 → 149.93 tok/s`** (`+6.61%` vs G2; `+30.85%` vs HF Ref `114.58`), and hits **`201.50 tok/s`** at $\tau=0.7$.
- **Visual:** [`p1-p2-p3.png`](p1-p2-p3.png) (P2 savings vs `M=64` scaling).

---

## Slice 2 — Attention & RoPE+KV CUDA Kernels *(Munasib Ilham, 3 slides)*

### Slide 5 — K2 Block Attention Kernel Evolution (`v1 → v3 Split-K`)
- **Unified attention contract:** Handles AR causal decoding (`M=1`), dLLM block-bidirectional decoding (`M=32`), P2 speculative passes (`M=64`), and prefix prefill (`M % 32 == 0`) with 6 Q heads sharing each KV head.
- **Optimization path:** Replaced global reductions and naive head loops with shared-memory K/V tile reuse across GQA groups (`v2`) and Split-K parallel key chunks + combine (`v3`) to boost SM occupancy at batch 1.
- **Visual / code ref:** [`csrc/k2_block_attention.cu`](../../csrc/k2_block_attention.cu).

### Slide 6 — Context-Length Sweep & Why Buckets Were Dropped
- **Graph-replayed microbenchmark (`RTX 4060 Laptop`, $L = 128..1024$):**
  - `M=1` (AR): **`10.24 → 12.24 µs`** (beating `hf_cat` `26.59 → 92.16 µs` and `torch` full-capacity `308.22 µs`).
  - `M=32` (dLLM denoise): **`25.60 → 68.40 µs`** (beats `hf_cat` `31.68 → 110.59 µs` across all $L \le 1024$).
- **Dropping length buckets:** `bucket=0` (single K2 capture) trades only ~`0.13 ms/pass` vs `bucket=256` while eliminating `4` redundant graph captures.
- **Visual:** [`attention-sweep-4060.png`](attention-sweep-4060.png).

### Slide 7 — K3 RoPE + KV Write & The `M=64` P2 Crossover Discovery
- **K3 RoPE + KV Write ([`csrc/k3_rope_kv_write.cu`](../../csrc/k3_rope_kv_write.cu)):** Rotates Q/K in-place from bucket-sliced `cos/sin` tables using device `q_start` and writes directly into static KV cache (`-0.61 ms/pass` end-to-end).
- **`M=64` attention crossover (`P2` vs `M=32`):** K2 `M=64` crosses `hf_cat` at **`L ≥ 512`** (`68.37 µs` vs `67.58 µs`) and scales to `123.68 µs` at `L=1024`; in full passes, `P2` adds `+1.50 ms` at `L=512` and `+4.35 ms` at `L=2048` (`attention = 6.70 ms`), defining the exact context boundary where P2 stays profitable (`L ≲ 1000`).

---

## Slice 3 — Token Selection & Fused Elementwise Kernels *(M Sadman Sakib, 3 slides)*

### Slide 8 — K1 Parallel Selection Kernel & Exact BF16 Thresholding
- **Hotspot:** Vocab size `V = 151,936` per `M=32` / `M=64` block creates massive memory traffic and temporary buffers in eager PyTorch (`select_commit`).
- **K1 ([`csrc/k1_select_commit.cu`](../../csrc/k1_select_commit.cu)):** Computes shifted softmax (`row max(i-1, 0)`), compares BF16-rounded probabilities with strict `>`, preserves leftmost ties, and forces highest-confidence masked commit when needed — single-block reduction without intermediate vocab writes.
- **Speedup:** `7.6×` on **RTX 3090** (`0.1325 → 0.0174 ms`, `139.7 GB/s`); `1.34×` on **RTX 4060** (`0.1126 → 0.0840 ms`).

### Slide 9 — K3 Fused Add+RMSNorm & SiLU×Mul + Packing
- **Fused residual RMSNorm ([`csrc/k3_add_rmsnorm.cu`](../../csrc/k3_add_rmsnorm.cu)):** Updates `residual += x` in place and outputs normalized BF16 in one pass (`-0.70 ms/pass` in engine waterfall).
- **Fused SwiGLU ([`csrc/k3_silu_mul.cu`](../../csrc/k3_silu_mul.cu)):** Consumes packed `gate_up`, matches exact BF16 `SiLU(gate)` rounding before multiplying `up` (`449.9 GB/s` at `M=64` on RTX 3090).
- **Visual:** [`selection-profile.md`](selection-profile.md) tables.

### Slide 10 — Engineering Lesson: Retaining Four-Stage Selection Over Ad-Hoc Fusion
- **Hypothesis tested:** Fusing candidate selection and cross-block commit buffers into a monolithic kernel ([`integration-m2.md`](integration-m2.md)).
- **Result:** Microbenchmark profiling on RTX 3090 demonstrated that the clean four-stage modular K1 pipeline beat or tied monolithic fusion while keeping `P1`/`P2` composability and passing all 27 real-tensor golden fixtures (`tests/test_ops.py`).
- **Rounding discipline:** Preserving contract BF16 rounding points explains slight exact-token shifts (`57/100` vs G2; `43/100` AR Ref vs AR Ours) with **zero accuracy loss** (`p ≥ 0.727`).

---

## Slice 4 — Accuracy Harness, Trace Analysis & P4 Rules *(Ayesha Shafique / `Aisha630`, 3 slides)*

### Slide 11 — Parity-Safe GSM8K-100 Evaluation & Hand Grading
- **Evaluation methodology ([`eval/gsm8k.py`](../../eval/gsm8k.py), [`eval/analyze.py`](../../eval/analyze.py)):** Identical user messages wrapped in each model's chat template, stopping at first stop token, paired **95% Wilson CIs** and **McNemar exact p-values** over `100` GSM8K problems with documented hand-grade overrides ([`eval/hand_grades.jsonl`](../../eval/hand_grades.jsonl)).
- **Baseline calibration:**
  - `Euler RTX 4000 Ada`: HF AR `79/100` (`72.89 tok/s`) vs HF dLLM $\tau=0.9$ `61/100` (`132.35 tok/s`).
  - `RTX 4060 Laptop`: HF AR `74/100` → **`AR Ours` `76/100` (`76.79 tok/s`, $p=0.727$)** vs **`dLLM Ours` `60–63/100` (`149.9–173.9 tok/s` at $\tau=0.9–0.8$, $p \ge 0.727$)**.
- **Visual:** [`accuracy.md`](accuracy.md) / [`speed-vs-accuracy-4060.png`](speed-vs-accuracy-4060.png).

### Slide 12 — Offline Traces & Data-Driven P2 Go / P3 No-Go
- **Trace instrumentation ([`dllm/trace.py`](../../dllm/trace.py), [`tools/dump_traces.py`](../../tools/dump_traces.py)):** Recorded per-pass guesses without corrupting timed runs.
- **P2 Go:** Offline trace prediction **`92.6%`** ($\tau=0.9$) and **`91.7%`** ($\tau=0.7$) closely predicted live RTX 4060 engine hit rates (**`90.6%`** and **`89.1%`**).
- **P3 No-Go:** Best candidate rule (`confidence > 0.5`) hit only **`35.5%`** on `56.1%` of passes — eliminating P3 before wasting engineering time on an unsupported 2-branch `M=64` attention kernel.
- **Visual:** [`hit-rates.md`](hit-rates.md) & [`p1-p2-p3.png`](p1-p2-p3.png).

### Slide 13 — Experimental P4 Commit Rules (`stable_guess` & `look_ahead`)
- **Opt-in Euler sweep ([`docs/report/commit-rules.png`](commit-rules.png)):**
  - `stable_guess > 0.8`: `65/100` @ `148.77 tok/s` (matches Ref `61/100` while cutting passes).
  - `look_ahead > 0.9`: `62/100` @ `150.93 tok/s`.
  - `stable_guess > 0.5`: collapses accuracy to `45/100` (`180.32 tok/s`).
- **Takeaway:** Safe approximate commit thresholds exist (`> 0.8`), but aggressive relaxation degrades chain-of-thought math rapidly.

---

## Slide 14 — G4 Synthesis: `llama.cpp`, Prose vs. GSM8K & Pareto Takeaways *(All)*
- **Apples-to-apples `llama.cpp` check (`RTX 4060 Laptop`, BF16):**
  - `llama-bench`: `pp128 = 6169.23 tok/s`, `tg128 = 75.68 tok/s` (`F16`: `75.20`).
  - Real prompts (`llama-cli`): `72.65 / 72.71 tok/s` e2e (`73.63 / 73.68` decode) vs our **`AR Ours` `76.60 / 76.93 tok/s`** (`76.79` GSM8K-100).
- **Domain dependence ([`grid-4060.png`](grid-4060.png)):**
  - **GSM8K ($\tau=0.9$):** `dLLM Ours` **`148.46 tok/s` (`2.16 tok/pass`)** beats `AR Ours` (`76.60`) by **`1.94×`**.
  - **Non-math prose ($\tau=0.9$):** `dLLM Ours` falls to **`81.77 tok/s` (`1.19 tok/pass`)** — nearly tied with `AR Ours` (`76.93`), and loses to `AR Ours` at $\tau=1.0$ (`70.01` vs `76.93`).
- **Pareto conclusion ([`speed-vs-accuracy-4060.png`](speed-vs-accuracy-4060.png)):** Choose **AR (`Qwen2.5-1.5B-Instruct`, CUDA Graphs + Packed QKV)** for maximum math accuracy (`76/100`) and consistent speed on open-ended prose (`76.9 tok/s`); choose **Fast-dLLM v2 ($\tau = 0.8–0.9$, 5-op + Packed + P2)** when structured/templated outputs sustain `>2.1 tok/pass` (`150–174 tok/s`, `~2–2.3×` AR).
- **Remaining reproducibility artifacts:** Deferred post-reboot `ncu` roofline ([`tools/ncu_kernels.sh`](../../tools/ncu_kernels.sh)), Euler G4 Slurm jobs ([`scripts/euler/README_g4.md`](../../scripts/euler/README_g4.md)), RTX 3090 runner ([`scripts/README_3090.md`](../../scripts/README_3090.md)).
