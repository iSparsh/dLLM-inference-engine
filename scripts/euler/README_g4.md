# Euler G4 Slurm Jobs (`NVIDIA RTX 4000 Ada Generation`)

These jobs fit cleanly inside the `instruction` partition's 45-minute wall-time limit, load `nvidia/cuda/13.0.0` with the system GCC (via `scripts/euler/job_template.sh`), and write structured results with `SLURM_JOB_ID` recorded in every `.meta.json`.

## 1. Local connection and checkout update

```bash
ssh CAE_USERNAME@euler.engr.wisc.edu
```

On Euler:

```bash
# First time only:
git clone https://github.com/iSparsh/dLLM-inference-engine.git

cd dLLM-inference-engine
git fetch origin
git switch main || git switch --track origin/main
git pull --ff-only
```

If you have not run first-time Euler setup yet, submit setup first:

```bash
sbatch scripts/euler/setup_env.sh
```

## 2. Submit G4 jobs (from the repo root on Euler)

Submit each job individually from `~/dLLM-inference-engine`:

```bash
sbatch scripts/euler/run_g4_ops.sh
sbatch scripts/euler/run_g4_grid_gsm8k.sh
sbatch scripts/euler/run_g4_grid_prose.sh
sbatch scripts/euler/run_g4_gsm8k_final.sh
```

## 3. Logs and outputs to inspect

Watch queue state with `squeue -u $USER`, then inspect `slurm-<JOB_ID>.out` for each job:

- `run_g4_ops.sh` → `pytest` summary + `results/ops_euler/`
- `run_g4_grid_gsm8k.sh` → 10-prompt GSM8K `{dLLM, AR} × {reference, ours}` grid → `results/grid_euler/`
- `run_g4_grid_prose.sh` → 10-prompt non-math prose grid → `results/grid_euler/`
- `run_g4_gsm8k_final.sh` → full GSM8K-100 AR + final 5-op + Packed + P2 parity & accuracy → `results/g4_gsm8k_euler_ref/` (HF Reference) and `results/g4_gsm8k_euler_ours/` (Ours), followed by `eval/analyze.py` on both folders

After the grid jobs finish, print the combined table on Euler with:

```bash
~/dllm-venv/bin/python bench/run_grid.py --summarize-only --out-dir grid_euler
```
