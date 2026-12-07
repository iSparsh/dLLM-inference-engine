# Euler Cluster Job Kit

Self-contained Slurm job scripts for UW Euler's `instruction` partition (`NVIDIA RTX 4000 Ada Generation` / `NVIDIA RTX 4000 SFF Ada`, 20 GB VRAM, `sm_89`). Every script loads `nvidia/cuda/13.0.0`, isolates per-job PyTorch JIT builds in node-local scratch (`/scratch/$USER/dllm_ext_$SLURM_JOB_ID`), loads model checkpoints offline from `~/hf_cache`, writes outputs exclusively to `results/euler/<script>/<SLURM_JOB_ID>/`, and prints a Markdown summary into `slurm-<JOBID>.out`.

Read the [course Slurm instructions](slurm_usage.md) and inspect [probe_122802.txt](probe_122802.txt) for cluster topology details.

---

## 1. One-Time Setup

Connect to Euler, clone or update the repository on `main`, and run the setup job once:

```bash
ssh CAE_USERNAME@euler.engr.wisc.edu
```

On the Euler login node:

```bash
# First time only:
git clone https://github.com/iSparsh/dLLM-inference-engine.git
cd dLLM-inference-engine
git switch main
git pull --ff-only

# Submit one-time environment setup (downloads models, builds venv, compiles CUDA ops):
sbatch scripts/euler/setup_env.sh
```

Watch the queue and inspect the Slurm log once the job completes:

```bash
squeue -u "$USER"
cat slurm-<JOBID>.out
```

A successful setup log ends with the `### Euler Environment Setup Summary` Markdown table, a smoke-test line (`example_axpy passed; generated tokens=..., passes=..., ms/pass=...`), and `Setup complete in ...`.

### Cluster Rules

- **Never run programs directly on the login node.** Compute workloads outside `sbatch` can result in account suspension; `job_template.sh` refuses local execution on any `*euler*` host when `SLURM_JOB_ID` is unset. Always submit from the checkout root via `sbatch scripts/euler/<script>.sh`.
- **45-minute partition cap / 30-minute job budget:** Euler's `instruction` partition enforces a 45-minute maximum wall-time limit. Every script in this kit requests `#SBATCH --time=00:30:00` (`-p instruction --gres=gpu:1 --cpus-per-task=2 --mem=20G`) and is sized for <= ~20 minutes on the RTX 4060 reference laptop so jobs fit safely with margin.

---

## 2. Job Scripts

Every script was verified end-to-end on an unloaded `NVIDIA GeForce RTX 4060 Laptop GPU` (AC power, `performance` profile). Euler's RTX 4000 Ada (`70 W`, `280 GB/s`) typically runs at similar speed or up to ~`1.2–1.5×` slower, leaving generous headroom under each script's 30-minute Slurm limit.

| Script | Purpose | RTX 4060 Measured (Estimated Euler Ada) | Output Folder |
|---|---|---|---|
| `setup_env.sh` | Install `uv` + `~/dllm-venv`, cache checkpoints in `~/hf_cache`, unpack golden tensors, compile ops, offline smoke test | `1m 04s` warm (`~10–15 min` cold download) | `results/euler/setup_env/<JOBID>/` |
| `run_tests.sh` | Unpack golden fixtures and run the full CPU + GPU `pytest` suite (`322` tests, incl. fresh JIT compile) | `3m 01s` (`~4–5 min`) | `results/euler/run_tests/<JOBID>/` |
| `bench_kernels.sh` | Graph-replayed op benchmarks (`ours` vs `torch`) + K2 `L=128..4096` sweep (`M=1,32,64`) vs `hf_cat` | `2m 52s` (`~3–4 min`) | `results/euler/bench_kernels/<JOBID>/` |
| `bench_engine.sh` | 9-bar ablation waterfall (`reference` through `5 ops + packed QKV + P2`) + `M=1..256` step-cost sweep | `11m 29s` (`~14–17 min`) | `results/euler/bench_engine/<JOBID>/` |
| `eval_gsm8k_subset.sh` | Seeded GSM8K subset (`seed=42`, `n=50` default) across `dLLM`/`AR` x `Ref`/`Ours` + paired McNemar agreement | `10m 09s` (`~12–15 min`) | `results/euler/eval_gsm8k_subset/<JOBID>/` |
| `bench_grid.sh` | End-to-end GSM8K + Prose throughput grid (`{dLLM, AR} x {Ref, Ours}`, `--suite both --repeats 1`) | `12m 41s` (`~15–19 min`) | `results/euler/bench_grid/<JOBID>/` |

### `setup_env.sh`

- **Measures / configures:** Installs `uv` if missing, syncs pinned Python 3.12 dependencies (`~/dllm-venv`), downloads both Hugging Face models (`Fast-dLLM-v2-1.5B` and `Qwen2.5-1.5B-Instruct`, ~6.2 GB total) into `~/hf_cache`, extracts tracked golden fixtures, precompiles CUDA ops, and verifies offline generation via `tools/smoke_test.py`.
- **Command:** `sbatch scripts/euler/setup_env.sh`
- **Output:** `results/euler/setup_env/<JOBID>/{setup_info.json,smoke.log}`
- **`slurm-<JOBID>.out` summary:** GPU model, software versions, cached checkpoint IDs, extracted fixture count, smoke-test timing line, and elapsed wall time.

### `run_tests.sh`

- **Measures:** Correctness of all custom CUDA kernels against PyTorch/golden fixtures (`tests/test_ops.py`), static-cache CUDA-graph decode parity (`tests/test_engine.py`), and all CPU unit tests. Always runs `tools/fetch_golden.sh` first so fixtures exist before collection.
- **Command:** `sbatch scripts/euler/run_tests.sh`
- **Output:** `results/euler/run_tests/<JOBID>/{pytest.log,test_summary.json}`
- **`slurm-<JOBID>.out` summary:** Pass/fail/skip totals, exit status, golden case count, and elapsed time.

### `bench_kernels.sh`

- **Measures:** CUDA-graph replay microbenchmarks (`bench/bench_op.py --graph`) comparing `ours` vs `torch` across `add_rmsnorm`, `rope_kv_write`, and `silu_mul` at `M in {1, 32, 64}`, `select_commit` at `M = 32` only, and the full K2 `block_attention` context-length sweep (`M in {1, 32, 64}`, `L in {128, 256, 512, 1024, 2048, 4096}`) against `hf_cat` and full-capacity `torch`.
- **Command:** `sbatch scripts/euler/bench_kernels.sh`
- **Output:** `results/euler/bench_kernels/<JOBID>/*.{meta.json,jsonl}`
- **`slurm-<JOBID>.out` summary:** Operator speedup table (`ours+graph` vs `torch+graph`) and full K2 `block_attention` `L = 128..4096` sweep table vs `hf_cat+graph`.

### `bench_engine.sh`

- **Measures:** Cumulative decode optimization waterfall (`Reference`, `Stage-1 Graphs`, incremental kernel additions, `+ packed QKV`, and `+ P2 Speculative Commit`) on 10 GSM8K prompts plus the full `M in {1..256}` cuBLAS-floor and pass-latency step-cost sweep at `L in {128, 512}`.
- **Command & optional arguments:**
  ```bash
  sbatch scripts/euler/bench_engine.sh
  # Optional overrides (defaults: --prompts 10 --repeats 3 --tau 0.9 --capacity 1024 --iters 30):
  sbatch scripts/euler/bench_engine.sh --prompts 10 --repeats 2
  ```
- **Output:** `results/euler/bench_engine/<JOBID>/{run_config.json,waterfall/,step_cost/}`
- **`slurm-<JOBID>.out` summary:** Config header, waterfall `ms/pass` & `tok/s` table, and `M = 1..256` step-cost / break-even `tok/pass` table.

### `eval_gsm8k_subset.sh`

- **Measures:** Accuracy (with hand-grade overrides from `eval/hand_grades.jsonl`), throughput (`tok/s`), forward passes, `tok/pass`, and paired McNemar agreement across a deterministic seeded random subset of `eval/gsm8k_100.jsonl` for four runs: `dLLM HF Ref`, `dLLM Ours (5 ops + packed QKV + P2)` at `tau`, `AR HF Ref`, and `AR Ours (5 ops + packed QKV)`.
- **Command & optional arguments:**
  ```bash
  sbatch scripts/euler/eval_gsm8k_subset.sh
  # Optional overrides (defaults: --seed 42 --n 50 --tau 0.9 --max-new-tokens 512):
  sbatch scripts/euler/eval_gsm8k_subset.sh --seed 7 --n 30
  ```
- **Output:** `results/euler/eval_gsm8k_subset/<JOBID>/{subset.json,ref/,ours/}` (chosen `problem_ids` are saved in `subset.json` and in each `.meta.json`).
- **`slurm-<JOBID>.out` summary:** Subset metadata (`seed`, `n`, `problem_ids`), accuracy table with 95% Wilson CIs and throughput, and pairwise exact-token / McNemar table.

### `bench_grid.sh`

- **Measures:** Full end-to-end throughput grid across `{dLLM (tau=1.0, 0.9, 0.7), AR} x {HF Reference, Final Ours}` on `eval/gsm8k_100.jsonl` and `eval/prose_prompts.jsonl` (`10` prompts per suite).
- **Command & optional arguments:**
  ```bash
  sbatch scripts/euler/bench_grid.sh
  # Optional overrides (defaults: --suite both --repeats 1 --prompts 10 --max-new-tokens 512 --capacity 1024):
  sbatch scripts/euler/bench_grid.sh --suite gsm8k --repeats 3
  ```
- **Output:** `results/euler/bench_grid/<JOBID>/{*.meta.json,*.jsonl,summary.json}`
- **`slurm-<JOBID>.out` summary:** Multi-suite throughput grid (`tok/pass`, `ms/pass`, `tok/s`, `P2 hit rate`).

---

## 3. Copying and Viewing Results Locally

Run these commands from your **local repository root**:

1. **Copy one job folder from Euler:**

   ```bash
   mkdir -p results/euler/<script>
   scp -r CAE_USERNAME@euler.engr.wisc.edu:~/dLLM-inference-engine/results/euler/<script>/<JOBID> results/euler/<script>/
   ```

2. **Reprint the job summary locally or inspect plots/comparisons:**

   ```bash
   # Re-render the Slurm Markdown summary from local JSONL/meta files:
   uv run --locked python scripts/euler/summarize_euler.py <setup|tests|kernels|engine|gsm8k|grid> results/euler/<script>/<JOBID>

   # Optional plots (write outputs into artifacts/ so docs/report/* stays untouched):
   uv run --locked python bench/plot_attention_sweep.py results/euler/bench_kernels/<JOBID> --out artifacts/attention-sweep-euler.png
   uv run --locked python bench/plot_waterfall.py results/euler/bench_engine/<JOBID>/waterfall --out artifacts/waterfall-euler.png
   uv run --locked python bench/plot_step_cost.py --results-dir results/euler/bench_engine/<JOBID>/step_cost --out artifacts/step-cost-euler.png

   # Optional GSM8K analysis & engine-vs-reference comparison:
   uv run --locked python eval/analyze.py results/euler/eval_gsm8k_subset/<JOBID>/ref --charts artifacts/euler_charts
   uv run --locked python eval/analyze.py results/euler/eval_gsm8k_subset/<JOBID>/ours --charts artifacts/euler_charts
   ```

3. **Share results cleanly:** Commit only your `results/euler/<script>/<JOBID>/` directory on a small branch (never overwrite `docs/report/*`) and open a PR with the job summary in the PR body:

   ```bash
   git switch -c results/euler-<script>-<JOBID>
   git add results/euler/<script>/<JOBID>
   git commit -m "results(euler): add <script> run <JOBID>"
   ```

---

## 4. Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `'module' command unavailable` or CUDA compiler errors | `job_template.sh` loads `nvidia/cuda/13.0.0` automatically and keeps the system GCC (do **not** load `gcc/14.3.0`). Make sure you submitted via `sbatch scripts/euler/<script>.sh` from the repository root. |
| JIT build failure or stale lock errors | Each job gets an isolated node-local `TORCH_EXTENSIONS_DIR` under `/scratch/$USER/dllm_ext_$SLURM_JOB_ID` (cleaned up on exit). If `/scratch` is unavailable it falls back to `/tmp`. Resubmitting assigns a fresh `<JOBID>` folder. |
| `Virtual environment not found` or `Cached checkpoints missing` | Run `sbatch scripts/euler/setup_env.sh` first and confirm `slurm-<JOBID>.out` finishes without error before submitting other jobs. |
| Job approaches the 30-minute wall-time limit | Trim repeats or sample count: `sbatch scripts/euler/bench_engine.sh --repeats 2`, `sbatch scripts/euler/eval_gsm8k_subset.sh --n 30`, or split `bench_grid.sh` per suite (`--suite gsm8k --repeats 3`, `--suite prose --repeats 3`). |
| Runs land on `RTX 4000 SFF Ada` vs `RTX 4000 Ada Generation` | Euler's `instruction` partition serves both Ada variants (`20 GB`, `sm_89`). Boost clocks and TDP differ slightly, so minor throughput variance across jobs is expected; every run records its exact GPU name and clocks in `.meta.json`, while analysis scripts normalize both under the `NVIDIA RTX 4000 Ada` family instead of rejecting mixed runs. |
| `Do not run jobs directly on an Euler node` | Submit with `sbatch scripts/euler/<script>.sh` instead of `bash scripts/euler/<script>.sh`. Standalone cluster diagnostics live in [`probe_euler.sh`](probe_euler.sh). |
