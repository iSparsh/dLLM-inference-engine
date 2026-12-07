# Quantitative Provenance Audit for `docs/paper/main.tex`

Every quantitative claim, hardware specification, kernel parameter, and benchmark number in `main.tex` is traced below to its authoritative repository file (and line or result sidecar). Claims flagged during the audit as unsourced or approximate assumptions were removed or replaced with measured values (documented in the bottom section).

---

## 1. Model Architecture & Hardware Specifications (Abstract, §§I, II, III, V)

| Claim / Number | Paper Section | Authoritative Source |
|---|---|---|
| 1.544B params, ~3.087 GB BF16 weights (28 layers: 2.620 GB; tied `lm_head`: 467 MB) | Abstract, §I, §II-A (Table I), §III-B | `docs/research/fastdllm-v2-survey.md:206-210`, `docs/research/pilot-measurements.md:25,94` |
| 28 layers, hidden 1,536, MLP 8,960, 12 Q / 2 KV heads (GQA 6:1), $d_h = 128$, vocab 151,936, RoPE $\theta = 10^6$, RMSNorm $\varepsilon = 10^{-6}$, BF16 | §II-A (Table I), §III-A | `docs/INTERFACES.md:40-51` |
| Block size $B=32$, sub-block window $W=8$, MASK=151665, EOS=151645, greedy $T=0$, no repetition penalty | §II-A (Table I) | `docs/INTERFACES.md:48-51` |
| KV cache size: 28,672 B/token (28 layers × 2 × 2 heads × 128 × 2 B) | §II-B | `docs/research/fastdllm-v2-survey.md:112` |
| RTX 4060 Laptop: Ada `sm_89`, 24 SMs, 8 GB GDDR6, 128-bit bus, 256 GB/s theoretical peak, 12.06 ms weight floor, 80 W performance cap | Abstract, §I, §II-B, §V-A | `docs/research/pilot-measurements.md:7,25`, `docs/research/fastdllm-v2-survey.md:210`, `results/profile_engine/*.meta.json` |
| Driver `620.85.02`, PyTorch `2.14.1+cu130`, `transformers` `4.53.x`, boosted clocks 2,505–2,535 MHz SM / 8,001 MHz mem | §V-A, §VI-A, §VI-E | `docs/report/waterfall.md:14`, `docs/report/step-cost.md:16`, `docs/report/g4-grid.md:3` |
| RTX 3090: Ampere `sm_86`, 82 SMs, 24 GB, 936 GB/s nominal peak, WSL2, Nsight Compute `2025.4.1` | §V-A, §VI-C | `docs/PLAN.md:191`, `docs/research/fastdllm-v2-survey.md:217`, `docs/report/selection-profile.md:5` |
| Euler cluster: RTX 4000 Ada Generation / RTX 4000 SFF Ada, `sm_89`, 20 GB VRAM, ~280 GB/s (SFF, 7,001 MHz) and ~342 GB/s (full-power card, 8,551 MHz, same 160-bit bus assumed), 45-min `instruction` partition limit, CUDA 13.0.0, system GCC 14.3.1 | §V-A, §VI-I | `docs/PLAN.md:192-196`, `docs/INTERFACES.md:204-205`, `scripts/euler/README.md:3,42`, `scripts/euler/probe_122802.txt:730-735`, `results/euler/bench_engine/146153/**/*.meta.json` |

---

## 2. Pilot Measurements & Reference Profiling (§§I, II, IV, VII)

| Claim / Number | Paper Section | Authoritative Source |
|---|---|---|
| Pilot power-profile artifact: 22 ms/pass under 45 W balanced profile (mem clock dropped 8,001 → 6,001 MHz) vs. 17.6 ms/pass under 80 W performance profile | §I, §V-A, §VII-A | `docs/PLAN.md:50,103,179`, `docs/research/pilot-measurements.md:7,144`, `docs/research/reference-profile.md:3,58` |
| Reference short-context ($L \approx 130$) profile: 17.6–17.8 ms/pass vs. ~13.6 ms cuBLAS floor, ~1,450 eager kernels (1,447 exact), $\ge 5$ host–device syncs | §I | `docs/PLAN.md:86,91-100`, `docs/research/reference-profile.md:11-13,32,41`, `docs/research/fastdllm-v2-survey.md:136` |
| Naive custom warp-per-row GEMM collapsed from 242 GB/s ($M=1$) to 24 GB/s ($M=32$) | §I, §VII-A | `docs/PLAN.md:88`, `docs/research/pilot-measurements.md:48-51` |
| Empty-kernel launch cost: 2.04 µs (stream) → 0.49 µs (CUDA Graph) | §II-B | `docs/research/pilot-measurements.md:20-21` (run 2 saved file) |
| HF attention path: ~15× logical KV traffic; 10.6 ms/pass across 28 layers at $L=4{,}096$ (0.88 / 3.09 / 10.58 ms at $L=128 / 1024 / 4096$) | §IV-B | `docs/research/fastdllm-v2-survey.md:113`, `docs/research/reference-profile.md:50-52` |

---

## 3. System Design & Kernel Parameters (§§III, IV, VIII)

| Claim / Number | Paper Section | Authoritative Source |
|---|---|---|
| Static KV cache `[28, 2, Lmax, 128]` (`Lmax=4096`), RoPE cos/sin `[Lmax, 128]`, packed $W_{\text{GU}} \in \mathbb{R}^{17920 \times 1536}$, packed $W_{\text{QKV}} \in \mathbb{R}^{2048 \times 1536}$ removing $28 \times 2 = 56$ linear launches/pass | §III-A, Fig. 1 | `dllm/engine/single_pass.py:25-67`, `docs/report/waterfall.md:77` |
| 2 side-stream warm-up passes before CUDA Graph capture; 4–6 int32 pinned host readback | §III-B, Fig. 1 | `dllm/engine/driver.py:102,249` |
| 256-token length buckets: 6 captures up to 1,024 tokens, up to 32 across 4,096; bucket-free capture with custom attention cuts captures 6→2 (3 with fusion) at $+0.11\text{--}0.12$ ms/pass | §III-B, §VI-A | `dllm/engine/driver.py:108-112`, `docs/report/waterfall.md:8,35-40`, `docs/report/p1-p2-p3.md:34` |
| Parallel selection: $\le 8$ window rows ($\approx 2.43$ MB vs. 9.72 MB across 32 rows), $V = 151{,}936$, 38 chunks × 4,096; $\tau_{\text{bf16}} = 0.8984375$, smallest passing 0.90234375; grids `(38,8)`/256, `8`/32, `(38,8)`/256, `1`/32 | §IV-A, Fig. 3 | `csrc/k1_select_commit.cu:7,74-77`, `docs/INTERFACES.md:121`, `docs/specs/selection.md:30`, `docs/report/selection-profile.md:9,25` |
| Three-stage fused selection test on RTX 3090: 18.43 µs median (18.43–20.48 µs, 3 runs) vs. 17.41 µs four-stage (+5.9%) | §IV-A | `docs/report/selection-profile.md:42` |
| Block-causal GQA: per-head baseline (128 threads); shared K/V-tile (256 threads/8 warps, 32-key tiles, 16-byte `uint4` loads, padded K stride $128+2=130$ BF16 = 65 words, 2–32 blocks); split-K ($C_k=64$, $R=8$ from sweep $C_k \in \{64..512\} \times R \in \{2..16\}$, $N_Q=6$, grid $(2, M/8, \lceil L_{\max}/64 \rceil)$, combine 128 threads, 4 warps/block) | §IV-B, Fig. 4 | `csrc/k2_block_attention.cu:9-25,48,116-128,328-333,408-472` |
| Split-K verification across 1,080 configs (chunk 32..4096, rows 1..16, unaligned `q_start`, NaN stale slots) | §VIII-C | `git show 5196bf2` commit message |
| Fused small ops: 57 RMSNorms, 28 RoPE+KV, 28 SiLU-mul per pass; RoPE block $64 \times 16$; RMSNorm 256 threads (192 active × 8 BF16 = 128-bit); SiLU-mul width 17,920, 128 threads × 8 BF16 | §IV-C | `csrc/k3_rope_kv_write.cu:4,93`, `csrc/k3_add_rmsnorm.cu:41-55,65`, `csrc/k3_silu_mul.cu:21-39`, `docs/specs/selection.md:36` |
| Automated tests: 27 real-model golden cases; 322 passing CPU+GPU tests | §V-C, §VI-I | `docs/INTERFACES.md:142`, `scripts/euler/README.md:53` |
| Euler test suite: 322 passed in 246.95 s, 27 golden cases, exit 0, RTX 4000 Ada Generation, commit 11617c9 (job 145859) | §VI-I | `results/euler/run_tests/145859/test_summary.json`, `pytest.log` |
| Euler seeded GSM8K subset (seed 759, n=50, τ=0.9, RTX 4000 SFF Ada, job 145777): dLLM ref 29/50 114.56 tok/s 2.05 tok/pass; dLLM ours 28/50 153.22 tok/s 2.15; AR ref 36/50 65.19 tok/s; AR ours 35/50 79.83 tok/s; McNemar ours-vs-ref 1.000 (both models), dLLM ours vs AR ours p=0.092 (3 vs 10); exact token match 22/50 and 24/50; SM clocks 1710–1725 (ours) vs 2070–2100 MHz (ref) | §VI-I (Table VII) | `uv run --locked python scripts/euler/summarize_euler.py gsm8k results/euler/eval_gsm8k_subset/145777` |
| Euler engine ablation (job 146153, RTX 4000 Ada Generation, commit 2005de1, 10 prompts, τ=0.9, capacity 1024, N=3): ms/pass 15.14 / 13.46 / 13.26 / 12.58 / 11.96 (bucketed) / 12.12 / 11.36 / 11.15 / 11.19; tok/s 137.2 / 154.4 / 156.7 / 165.2 / 168.7 / 166.4 / 171.4 / 181.1 / 186.3; passes 920 / 920 / 920 / 920 / 933 / 933 / 1,007 / 945 / 926; tokens 1,912 (reference and stage-1); `gsm8k-0052` 114/210, 209/308, 132/206, 175/279 passes/tokens; fusion 54/60 seeds, 813 → 751 passes on the other nine prompts; clocks 2,310–2,325/8,551 MHz | §VI-I (Table VIII) | `results/euler/bench_engine/146153/waterfall/*.jsonl`, `*.meta.json`; laptop comparisons from `docs/report/waterfall.md:5-8,22-30` |
| Euler step cost (job 146153, 30 replays): cuBLAS floor 9.514 ($M=1$), 10.047 ($M=32$), 10.391 ($M=64$), 13.378 ms ($M=256$); break-even at $M=32$ 1.117 ($L=128$), 1.128 ($L=512$); floor ratio 12.580 / 9.514 = 1.32×; peak bandwidth 2 × 8,551 MHz × 160 bit / 8 = 342 GB/s vs. 256 GB/s; 48 SMs vs. 24 | §VI-I | `results/euler/bench_engine/146153/step_cost/*.jsonl`, `docs/report/step-cost.md:22-33`, `scripts/euler/probe_122802.txt:730-735` (SFF variant: 48 SMs, 160-bit bus) |
| Euler kernel microbenchmarks (job 146152, RTX 4000 Ada Generation, commit 2005de1): `select_commit` 15.4 vs. 96.2 µs (6.26×); `rope_kv_write` 2.66–3.11×; `add_rmsnorm` 1.44–1.89×; `silu_mul` 0.99–1.22×; attention vs. HF path: $M=1$ 2.02× ($L=128$), 9.41× (0.0260 vs. 0.2447 ms, $L=4{,}096$); $M=32$ 1.11× to 1.91× (0.1505 vs. 0.2877 ms); $M=64$ 0.1505 vs. 0.1608 ms ($L=2{,}048$), 0.3041 vs. 0.3011 ms ($L=4{,}096$); laptop $M=32$, $L=4{,}096$: 0.3776 / 0.2386 = 1.58× | §VI-D, §VI-I | `results/euler/bench_kernels/146152/*.jsonl`, `docs/report/waterfall.md:48-59` |
| Euler throughput grid (job 146333, RTX 4000 Ada Generation, commit 2005de1, 10 prompts per suite, 1 run, 2,355–2,370/8,551 MHz): GSM8K / prose tok/s: dLLM ref τ=0.9 139.24 / 79.75; dLLM ours τ=1.0 91.85 / 91.14, τ=0.9 186.89 / 108.61 (2.084 / 1.211 tok/pass, fusion 54/60 and 79/107), τ=0.7 269.70 / 124.78; AR ref 73.35 / 74.34; AR ours 100.46 / 100.54; ratios 186.89/100.46 = 1.86×, 108.61/100.54 = 1.080, 269.70/100.46 = 2.68×, 124.78/100.54 = 1.24, 100.46/73.35 = 1.37×, 100.54/74.34 = 1.35×, 186.89/139.24 = 1.34×, 108.61/79.75 = 1.36× | §VI-I (Table IX) | `results/euler/bench_grid/146333/*.jsonl`, `summary.json`; laptop comparisons from `docs/report/g4-grid.md` |
| Hand-grade corrections: 14 entries | §IX (Ayesha) | `eval/hand_grades.jsonl` |

---

## 4. End-to-End Ablation Waterfall & Single-Pass Profile (§§VI-A, VI-B)

| Claim / Number | Paper Section | Authoritative Source |
|---|---|---|
| Waterfall (10 GSM8K prompts, $\tau=0.9$, $N=3$, capacity 1,024, 2520/8001 MHz): HF Ref 17.79 ms (115.4 tok/s, 918p) → Graphs+PyTorch 16.92 (121.3) → +Select+SiLU 16.61 (123.6) → +RoPE/KV 16.00 (128.3) → +GQA bucket 256 15.23 (132.9) / no buckets 15.34 (131.9) → +Add/RMSNorm 14.64 (135.6) → +Packed QKV 14.45 (140.5, 1.22×, 917p) → +Commit–Denoise Fusion 14.51 (148.5, 1.29×, 861p) | Abstract, §VI-A (Fig. 5, Table II) | `docs/report/waterfall.md:20-29`, `docs/report/g4-grid.md:23-32`, `results/waterfall/*.jsonl`, `results/g3_p1_p2/*.jsonl` |
| Capacity-4096 bucket drop: 15.24 vs. 15.36 ms/pass (+0.12 ms/pass, 6→2 captures) | §VI-A | `docs/report/waterfall.md:37-40`, `results/bucket_ablation/*.jsonl` |
| Single-pass profile ($M=32$, capacity 1,024): launches 1,827 → 418 → 306 (5.97×); median 16.735 → 14.533 → 14.326 ms ($L=128$); GPU busy 14.352 ms with 13.389 ms cuBLAS (93.3%); `other` 2.256 → 0.023 ms (98×); $L=512$ stock 17.469 vs. 5 ops 15.083 ms | Abstract, §VI-B (Fig. 6, Table III) | `docs/report/waterfall.md:69-77`, `results/profile_engine/*.jsonl` |

---

## 5. Nsight Compute & Kernel Microbenchmarks (§§VI-C, VI-D)

| Claim / Number | Paper Section | Authoritative Source |
|---|---|---|
| RTX 4060 Nsight Compute (`M=32`): Split-K main cold $L=1024$ (74.53 µs, SM 56.2%, DRAM 6.9% / 17.62 GB/s, L2 86.4%, 124 regs); combine cold $L=1024$ (15.55 µs, SM 8.8%, DRAM 80.9% / 206.25 GB/s, L2 7.8%, 40 regs); main cold $L=4096$ (259.39 µs, SM 63.2%, DRAM 6.5% / 16.72 GB/s, L2 88.5%); combine cold $L=4096$ (54.94 µs, SM 7.9%, DRAM 91.1% / 232.84 GB/s, L2 3.8%); warm occupancy 30.8% achieved / 33.3% theoretical | §VI-C (Table IV) | `results/ncu/k2_block_attention_cold_L1024.csv`, `results/ncu/k2_block_attention_cold_L4096.csv`, `results/ncu/k2_block_attention.csv` |
| RTX 4060 Nsight Compute warm (`M=32`): selection stages 6.75 / 1.89 / 5.28 / 2.30 µs; residual+RMSNorm 2.14 µs (L2 95.3%); RoPE+KV 2.62 µs (L2 95.4%); SiLU-mul 3.17 µs (L2 98.6%) | §VI-C (Table IV) | `results/ncu/k1_select_commit.csv`, `results/ncu/k3_add_rmsnorm.csv`, `results/ncu/k3_rope_kv_write.csv`, `results/ncu/k3_silu_mul.csv` |
| RTX 3090 microbenchmarks & Nsight: selection 17.41 vs. 132.53 µs (7.61×), partial 301 GB/s read BW, candidate 0.16 MB vs. partial 2.54 MB (15.6×); SiLU-mul 1.14–1.34× ($M=32,64$, up to 449.9 GB/s); Add+RMSNorm 1.11–2.02× ($M=1,32,64$) | §VI-C, §VIII-B | `docs/report/selection-profile.md:15-38` |
| K2 context-length sweep ($L \in \{128..4096\}$, $M \in \{1, 32, 64\}$, capacity 4,096): $M=1$ 0.0102 vs. 0.0266 ms (2.6× at 128) & 0.0297 vs. 0.3113 ms (10.5× at 4096, vs. 0.0679 unmasked SDPA); $M=32$ 0.2386 vs. 0.3776 ms at 4096 (~3.89 ms over 28 layers); $M=64$ 0.0265 vs. 0.0317 (128), 0.0409 vs. 0.0440 (256), crossover at 512 (0.0684 vs. 0.0676) to 4096 (0.4595 vs. 0.3922) | §VI-D (Fig. 7) | `docs/report/waterfall.md:46-63`, `results/attention_4060/*.jsonl` |

---

## 6. Step-Cost Scaling, Throughput Grid, & `llama.cpp` Calibration (§§VI-E, VI-F)

| Claim / Number | Paper Section | Authoritative Source |
|---|---|---|
| Step-cost sweep ($M=1..256$, capacity 1,024, 30 replays, 2535/8001 MHz): cuBLAS floor 12.58 ($M=1$), 13.31 ($M=32$, +5.8%), 13.75 ($M=64$, +9.3%), 15.88 ($M=128$), 28.60 ms ($M=256$); full pass $L=128$: 12.93, 14.33, 14.93, 18.29, 33.57 ms; $M=32$ custom GQA (14.89 ms at $L=512$) vs. $M=16$ PyTorch SDPA (15.34 ms); break-even at $M=32$: 1.108 ($L=128$) and 1.149 ($L=512$) tok/pass | Abstract, §II-B, §VI-E (Fig. 8), §VII-B | `docs/report/step-cost.md:7-33`, `results/step_cost_4060/*.jsonl` |
| Throughput grid (10 prompts/suite, $N=3$): GSM8K dLLM Ours 70.55 / 148.46 / 214.53 tok/s (1.02 / 2.16 / 3.13 tok/pass; P2 hit 92.9 / 89.7 / 94.1%); Prose dLLM Ours 70.01 / 81.77 / 98.03 tok/s (1.02 / 1.19 / 1.42 tok/pass; P2 hit 64.2 / 67.0 / 67.6%); AR Ours 76.60 (GSM8K, 13.06 ms/pass) & 76.93 (Prose, 13.00 ms/pass); AR HF Ref 63.41 & 63.74; ratios: 148.46/76.60 = 1.94×, 214.53/76.60 = 2.80×, 148.46/72.66 = 2.04×, 81.77/76.93 = +6.3% | Abstract, §VI-F (Fig. 9, Table V), §VII-C | `docs/report/g4-grid.md:8-11,42-59`, `results/grid_4060/summary.json` |
| CUDA `llama.cpp` BF16 calibration: `llama-bench` (`-p 128 -n 128 -r 5`) 75.70 tok/s decode / 6,180.79 tok/s prefill; `llama-cli` 72.66 / 72.60 tok/s e2e (73.76 / 73.64 decode); AR Ours +5.4–6.0% above `llama-cli` e2e | Abstract, §I, §VI-F (Fig. 9, Table V) | `docs/report/g4-grid.md:12,72-79`, `results/llamacpp_4060/*.json` |

---

## 7. GSM8K-100 Accuracy, Hand Grading, & Pass-Reduction Strategies (§§V-B, VI-G, VI-H, VI-I)

| Claim / Number | Paper Section | Authoritative Source |
|---|---|---|
| GSM8K-100 protocol: seed 759, 512-token cap; `####` used in 23/100 (AR) vs. 49–61/100 (dLLM); 12 hand-grade corrections (11 false negatives, 1 looping false positive) | §V-B | `docs/INTERFACES.md:192`, `docs/report/accuracy.md:9-11,77`, `eval/hand_grades.jsonl` |
| RTX 4060 GSM8K-100 accuracy & throughput: AR Ref 74/100 (64.29 tok/s), AR Ours 76/100 (76.79 tok/s, $p=0.727$, 71 both / 5 ours / 3 ref, 43/100 exact tokens); dLLM Ref 61/61/62/60 at $\tau=1.0/0.9/0.8/0.7$ (55.62 / 114.58 / 131.02 / 150.91 tok/s); dLLM Ours no-fusion 59/100 (140.64 tok/s, $p=0.688$, 44/100 exact); dLLM Ours+fusion 63/60/63/55 at $\tau=1.0/0.9/0.8/0.7$ (70.49 / 149.93 / 173.90 / 201.50 tok/s, $p=0.727 / 1.000 / 0.727 / 0.263$ vs. dLLM Ref, $p \le 0.035$ vs. AR Ref); rightward shift +27–34%; $\tau=1.0 \to 0.8$ gain $173.90 / 70.49 = 2.47\times$ | Abstract, §VI-G (Fig. 10, Table VI) | `docs/report/g4-grid.md:13,89-103`, `docs/report/waterfall.md:96-100`, `results/g{2,3,4}_gsm8k_4060/*.jsonl` |
| Euler reference $\tau$-sweep & heuristic commit rules: AR 79%, dLLM 65% ($\tau=1.0$, $p=0.016$), 61% ($\tau=0.9$, 104 p/prob), 63% ($\tau=0.8$, 89 p/prob, -14% passes), 40% ($\tau=0.5$); look-ahead >0.98 (62%, 99 p/prob, -5%), look-ahead >0.9 (62%, 89 p/prob, -14%), stable-guess >0.8 (65%, 94 p/prob, -10%, $p=0.219$), stable-guess >0.5 (45%, 76 p/prob, -27%, $p=0.002$) | §VI-G (Fig. 11) | `docs/report/accuracy.md:19-25,45-57`, `results/gsm8k/*.jsonl` |
| Early EOS ablation (10 GSM8K prompts, $\tau=0.9$, $N=3$): 1,026 (948+68) → 917 (849+58) passes (-109, -10.6%), 125.57 → 140.46 tok/s (+11.9%), 100% bitwise identical | §VI-H (Fig. 12) | `docs/report/p1-p2-p3.md:7,22-25`, `results/g3_p1_p2/*.jsonl` |
| Speculative commit–denoise fusion: 30-problem trace hit rate 92.6% (175/189, $\tau=0.9$) & 91.7% (176/192, $\tau=0.7$) vs. 70% bar; live GSM8K-100 $\tau=0.9$: 598/660 hits (90.6%), 10,226 → 9,656 passes (-5.57%), 149.34 → 141.80 s (-5.05%), 140.64 → 149.93 tok/s (+6.61%), $p=1.000$; $\tau=0.7$: 598/671 hits (89.1%), 7,803 → 7,198 passes (-7.75%), 185.71 → 201.50 tok/s (+8.50%, $p=0.688$); net gain $+11.77\text{--}12.36$ ms/attempt across $L=128..2048$ | Abstract, §VI-H (Fig. 12) | `docs/report/hit-rates.md:10`, `docs/report/p1-p2-p3.md:8-9,53-62,71-75`, `results/g3_gsm8k_4060/*.jsonl`, `results/profile_p2/*.jsonl` |
| Speculative two-step denoising NO-GO: 30-problem trace hit rate $h=47.3\%$ ($f=67.0\%$, $\tau=0.9$) & $h=35.5\%$ ($f=56.1\%$, $\tau=0.7$ vs. 40% bar); measured $c(L)$: +4.29% ($L=128$), +10.10% ($512$), +15.48% ($1024$), +24.45% ($2048$); $(1+hf)/(1+fc(L))$ ceiling 1.28× → 1.23× → 1.19× → 1.13× ($\tau=0.9$) and 1.17× → 1.05× ($\tau=0.7$) vs. pilot GEMM-only $c=2.2\%$ | §VI-H (Fig. 12) | `docs/report/hit-rates.md:12-14,24-32`, `docs/report/p1-p2-p3.md:10,71-75,81-96`, `results/hit_rates/*.jsonl`, `results/profile_p2/*.jsonl` |
| Euler 30-min Slurm kit runtimes: measured `setup_env` 8m 14s (job 145776), `run_tests` 4m 12s (job 145859), `eval_gsm8k_subset` 12m 22s (job 145777); `bench_kernels` 4m 12s (job 146152), `bench_engine` 19m 14s (job 146153), `bench_grid` 16m 50s (job 146333) | §VI-I | `results/euler/run_tests/145859/test_summary.json`, PR #22, #25 and #26 bodies, `scripts/euler/README.md` |
| 8-bit weight quantization theoretical floor (~6–7 ms on RTX 4060); full GSM8K size (1,319 problems) | §IX | `docs/research/fastdllm-v2-survey.md:292`, `docs/PLAN.md:174` |

---

## 8. Claims Flagged & Corrected / Removed During Audit

1. **Removed unsourced pruning-ratio claim in Fig. 3 caption:** Earlier draft wrote *"eliminates over 90% of candidate-search memory reads."* `docs/report/selection-profile.md:38` explicitly notes that while RTX 3090 candidate DRAM reads (0.16 MB) are 15.6× smaller than partial reads (2.54 MB), there is no unpruned control separating pruning from L2 caching. Replaced in Fig. 3 caption with the exact proven property (skipping chunks whose maximum cannot tie the global maximum), and added the explicit caveat in §VI-C.
2. **Replaced unmeasured TFLOPS / ridge estimate in §II-B:** Earlier draft quoted *"~20–30 TFLOPS effective BF16 tensor throughput, ridge point near $M \approx 80\text{--}115$."* `docs/research/fastdllm-v2-survey.md:213` marks 20 TFLOPS as an unmeasured assumption. Replaced with our directly measured 28-layer cuBLAS plateau ($12.58 \to 13.75$ ms through $M=64$, compute knee at $M \ge 96$) from `docs/report/step-cost.md`.
3. **Replaced approximate `~90–95%` cuBLAS bandwidth claim in §VII-A:** Replaced with exact computed figures from `3.087 GB / 12.58 ms = 245 GB/s` (96% of 256 GB/s) and `3.087 GB / 13.31 ms = 232 GB/s` (91%).
4. **Tightened AR-vs-dLLM accuracy gap range (§§VI-G, VII-C):** Clarified exact ranges: 11–13 pts at $\tau=1.0$ on RTX 4060 (74–76% vs. 61–63%), 14 pts at $\tau=1.0$ on Euler (79% vs. 65%), and 11–16 pts across $\tau \in \{0.8, 0.9, 1.0\}$ on RTX 4060.
5. **Tightened test count (§V-C) and `llama.cpp` margin (§VI-F):** Unified test count to the current 322 tests on `main` (`scripts/euler/README.md:53`) and replaced `+5%` with the exact measured `+5.4–6.0%` (`76.60/72.66` and `76.93/72.60`).
