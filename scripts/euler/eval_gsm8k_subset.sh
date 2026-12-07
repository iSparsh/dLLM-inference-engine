#!/usr/bin/env bash
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=00:30:00
# Evaluate a seeded random subset of GSM8K-100 across dLLM/AR Reference vs Final Ours engine.
set -euo pipefail

SEED=42
N=50
TAU=0.9
MAX_NEW_TOKENS=512

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed)
      SEED="${2:?--seed requires a value}"
      shift 2
      ;;
    --n)
      N="${2:?--n requires a value}"
      shift 2
      ;;
    --tau)
      TAU="${2:?--tau requires a value}"
      shift 2
      ;;
    --max-new-tokens)
      MAX_NEW_TOKENS="${2:?--max-new-tokens requires a value}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: sbatch scripts/euler/eval_gsm8k_subset.sh [--seed S] [--n N] [--tau TAU] [--max-new-tokens TOK]"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit the job with sbatch from the checkout root}"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi

# shellcheck source=scripts/euler/job_template.sh
source "$REPO_ROOT/scripts/euler/job_template.sh"

euler_init_out_dir eval_gsm8k_subset
mkdir -p "$OUT_DIR/ref" "$OUT_DIR/ours"

python - "$OUT_DIR/subset.json" "$SEED" "$N" "$TAU" "$MAX_NEW_TOKENS" "$RUN_ID" "$EULER_GPU_NAME" <<'PY'
import json
import sys
from pathlib import Path

from eval.gsm8k import PROBLEMS, select_problems

all_problems = [json.loads(line) for line in PROBLEMS.read_text().splitlines() if line.strip()]
seed = int(sys.argv[2])
n = int(sys.argv[3])
subset = select_problems(all_problems, seed=seed, n=n)
payload = {
    "seed": seed,
    "n": n,
    "tau": float(sys.argv[4]),
    "max_new_tokens": int(sys.argv[5]),
    "run_id": sys.argv[6],
    "gpu": sys.argv[7],
    "problem_ids": [p["id"] for p in subset],
}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2) + "\n")
PY

python eval/gsm8k.py --model dllm --engine reference --tau "$TAU" --max-new-tokens "$MAX_NEW_TOKENS" --seed "$SEED" --n "$N" --out "$OUT_DIR/ref"
python eval/gsm8k.py --model dllm --engine ours --ours all --packed-qkv --p2 --tau "$TAU" --max-new-tokens "$MAX_NEW_TOKENS" --seed "$SEED" --n "$N" --out "$OUT_DIR/ours"
python eval/gsm8k.py --model ar --engine reference --max-new-tokens "$MAX_NEW_TOKENS" --seed "$SEED" --n "$N" --out "$OUT_DIR/ref"
python eval/gsm8k.py --model ar --engine ours --ours all --packed-qkv --max-new-tokens "$MAX_NEW_TOKENS" --seed "$SEED" --n "$N" --out "$OUT_DIR/ours"

python scripts/euler/summarize_euler.py gsm8k "$OUT_DIR"
echo "Finished eval_gsm8k_subset.sh in $(euler_elapsed_seconds)s"
