#!/usr/bin/env bash
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=00:30:00
# Measure the end-to-end ablation waterfall (including P2) and the M=1..256 step-cost sweep.
set -euo pipefail

PROMPTS=10
REPEATS=3
TAU=0.9
CAPACITY=1024
ITERS=30

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prompts)
      PROMPTS="${2:?--prompts requires a value}"
      shift 2
      ;;
    --repeats)
      REPEATS="${2:?--repeats requires a value}"
      shift 2
      ;;
    --tau)
      TAU="${2:?--tau requires a value}"
      shift 2
      ;;
    --capacity)
      CAPACITY="${2:?--capacity requires a value}"
      shift 2
      ;;
    --iters)
      ITERS="${2:?--iters requires a value}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: sbatch scripts/euler/bench_engine.sh [--prompts N] [--repeats R] [--tau TAU] [--capacity C] [--iters K]"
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

euler_init_out_dir bench_engine
mkdir -p "$OUT_DIR/waterfall" "$OUT_DIR/step_cost"

python - "$OUT_DIR/run_config.json" "$PROMPTS" "$REPEATS" "$TAU" "$CAPACITY" "$ITERS" "$RUN_ID" "$EULER_GPU_NAME" <<'PY'
import json
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(
    json.dumps(
        {
            "prompts": int(sys.argv[2]),
            "repeats": int(sys.argv[3]),
            "tau": float(sys.argv[4]),
            "capacity": int(sys.argv[5]),
            "iters": int(sys.argv[6]),
            "run_id": sys.argv[7],
            "gpu": sys.argv[8],
        },
        indent=2,
    )
    + "\n"
)
PY

wf_flags=()
sc_flags=()
if [[ "$EULER_LOCAL_MODE" == "0" ]]; then
  wf_flags+=(--allow-any-power)
  sc_flags+=(--skip-power-check)
fi

python bench/run_waterfall.py \
  --prompts "$PROMPTS" \
  --repeats "$REPEATS" \
  --tau "$TAU" \
  --capacity "$CAPACITY" \
  --out-dir "$OUT_SUBDIR/waterfall" \
  ${wf_flags[@]+"${wf_flags[@]}"}

for ((rep = 1; rep <= REPEATS; rep++)); do
  python bench/bench_generate.py \
    --engine ours \
    --model dllm \
    --ours all \
    --packed-qkv \
    --p2 \
    --prompts "$PROMPTS" \
    --tau "$TAU" \
    --capacity "$CAPACITY" \
    --tag all_5_ops_packed_qkv_p2 \
    --repeat "$rep" \
    --out-dir "$OUT_SUBDIR/waterfall"
done

python bench/run_step_cost.py \
  --iters "$ITERS" \
  --capacity "$CAPACITY" \
  --out-dir "$OUT_SUBDIR/step_cost" \
  ${sc_flags[@]+"${sc_flags[@]}"}

python scripts/euler/summarize_euler.py engine "$OUT_DIR"
echo "Finished bench_engine.sh in $(euler_elapsed_seconds)s"
