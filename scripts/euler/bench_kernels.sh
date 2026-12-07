#!/usr/bin/env bash
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=00:30:00
# Graph-replayed op benchmarks (ours vs torch at valid shapes) + K2 L=128..4096 sweep vs hf_cat.
set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit the job with sbatch from the checkout root}"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi

EULER_REQUIRE_MODELS=0
export EULER_REQUIRE_MODELS

# shellcheck source=scripts/euler/job_template.sh
source "$REPO_ROOT/scripts/euler/job_template.sh"

euler_init_out_dir bench_kernels

for op in add_rmsnorm rope_kv_write silu_mul; do
  for m in 1 32 64; do
    python bench/bench_op.py --op "$op" --backend ours --m "$m" --graph --out-dir "$OUT_DIR"
    python bench/bench_op.py --op "$op" --backend torch --m "$m" --graph --out-dir "$OUT_DIR"
  done
done

# select_commit operates on single-block logits (M=32 only)
python bench/bench_op.py --op select_commit --backend ours --m 32 --graph --out-dir "$OUT_DIR"
python bench/bench_op.py --op select_commit --backend torch --m 32 --graph --out-dir "$OUT_DIR"

# K2 block_attention full context-length sweep (M in {1, 32, 64}, L in {128..4096})
python bench/bench_op.py --op block_attention --backend ours --sweep-L --graph --out-dir "$OUT_DIR"
python bench/bench_op.py --op block_attention --baseline hf_cat --sweep-L --graph --out-dir "$OUT_DIR"
python bench/bench_op.py --op block_attention --backend torch --sweep-L --graph --out-dir "$OUT_DIR"

python scripts/euler/summarize_euler.py kernels "$OUT_DIR"
echo "Finished bench_kernels.sh in $(euler_elapsed_seconds)s"
