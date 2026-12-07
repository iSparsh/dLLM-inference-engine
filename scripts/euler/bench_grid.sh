#!/usr/bin/env bash
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=00:30:00
# Measure the GSM8K + Prose throughput grid across {dLLM, AR} x {reference, final engine}.
set -euo pipefail

SUITE=both
REPEATS=1
PROMPTS=10
MAX_NEW_TOKENS=512
CAPACITY=1024

while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite)
      SUITE="${2:?--suite requires a value}"
      shift 2
      ;;
    --repeats)
      REPEATS="${2:?--repeats requires a value}"
      shift 2
      ;;
    --prompts)
      PROMPTS="${2:?--prompts requires a value}"
      shift 2
      ;;
    --max-new-tokens)
      MAX_NEW_TOKENS="${2:?--max-new-tokens requires a value}"
      shift 2
      ;;
    --capacity)
      CAPACITY="${2:?--capacity requires a value}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: sbatch scripts/euler/bench_grid.sh [--suite gsm8k|prose|both] [--repeats R] [--prompts P] [--max-new-tokens TOK] [--capacity C]"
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

euler_init_out_dir bench_grid

grid_flags=()
if [[ "$EULER_LOCAL_MODE" == "0" ]]; then
  grid_flags+=(--skip-power-check)
fi

python bench/run_grid.py \
  --suite "$SUITE" \
  --repeats "$REPEATS" \
  --prompts "$PROMPTS" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --capacity "$CAPACITY" \
  --out-dir "$OUT_SUBDIR" \
  ${grid_flags[@]+"${grid_flags[@]}"}

python scripts/euler/summarize_euler.py grid "$OUT_DIR"
echo "Finished bench_grid.sh in $(euler_elapsed_seconds)s"
