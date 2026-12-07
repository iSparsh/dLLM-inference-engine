#!/usr/bin/env bash
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=00:45:00
# Submit from the checkout root: sbatch scripts/euler/run_g4_ops.sh
source "${SLURM_SUBMIT_DIR:?Submit from the repo root}/scripts/euler/job_template.sh"

bash tools/fetch_golden.sh
python -m pytest -q -rs

OUT="results/ops_euler"
mkdir -p "$OUT"

# Graph-replayed K2 attention sweep across M={1,32,64} and L={128..1024}
python bench/bench_op.py --op block_attention --backend ours --sweep-L --graph --out-dir "$OUT"
python bench/bench_op.py --op block_attention --backend torch --sweep-L --graph --out-dir "$OUT"
python bench/bench_op.py --op block_attention --backend torch --baseline hf_cat --m 32 --L 128 --graph --out-dir "$OUT"
python bench/bench_op.py --op block_attention --backend torch --baseline hf_cat --m 64 --L 128 --graph --out-dir "$OUT"

# Remaining 4 operators at decode/AR/prefill shapes (graph-replayed)
for m in 1 32 64; do
  python bench/bench_op.py --op rope_kv_write --backend ours --m "$m" --graph --out-dir "$OUT"
  python bench/bench_op.py --op rope_kv_write --backend torch --m "$m" --graph --out-dir "$OUT"
  python bench/bench_op.py --op add_rmsnorm --backend ours --m "$m" --graph --out-dir "$OUT"
  python bench/bench_op.py --op add_rmsnorm --backend torch --m "$m" --graph --out-dir "$OUT"
  python bench/bench_op.py --op silu_mul --backend ours --m "$m" --graph --out-dir "$OUT"
  python bench/bench_op.py --op silu_mul --backend torch --m "$m" --graph --out-dir "$OUT"
done

python bench/bench_op.py --op select_commit --backend ours --m 32 --graph --out-dir "$OUT"
python bench/bench_op.py --op select_commit --backend torch --m 32 --graph --out-dir "$OUT"
python bench/bench_op.py --op select_commit --backend ours --m 64 --graph --out-dir "$OUT"
python bench/bench_op.py --op select_commit --backend torch --m 64 --graph --out-dir "$OUT"
