#!/usr/bin/env bash
# Standalone G4 benchmark runner for an RTX 3090 workstation (Ampere SM 8.6).
# Run from the repository root after checking out `main`:
#   bash scripts/run_3090_g4.sh
set -euo pipefail

[[ -f pyproject.toml ]] || { echo "Run from the repository root" >&2; exit 1; }
export CUDA_HOME="${CUDA_HOME:-/opt/cuda}"

uv sync --locked
bash tools/fetch_golden.sh
uv run --locked python tools/download_models.py

# 1. Full test verification (CPU + CUDA ops + engine parity)
uv run --locked pytest -q -rs

# 2. Micro-op sweeps (graph-replayed)
OPS_OUT="results/ops_3090"
mkdir -p "$OPS_OUT"
uv run --locked python bench/bench_op.py --op block_attention --backend ours --sweep-L --graph --out-dir "$OPS_OUT"
uv run --locked python bench/bench_op.py --op block_attention --backend torch --sweep-L --graph --out-dir "$OPS_OUT"
for op in rope_kv_write add_rmsnorm silu_mul; do
  for m in 1 32 64; do
    uv run --locked python bench/bench_op.py --op "$op" --backend ours --m "$m" --graph --out-dir "$OPS_OUT"
    uv run --locked python bench/bench_op.py --op "$op" --backend torch --m "$m" --graph --out-dir "$OPS_OUT"
  done
done
for m in 32 64; do
  uv run --locked python bench/bench_op.py --op select_commit --backend ours --m "$m" --graph --out-dir "$OPS_OUT"
  uv run --locked python bench/bench_op.py --op select_commit --backend torch --m "$m" --graph --out-dir "$OPS_OUT"
done

# 3. End-to-end 10-prompt grid (GSM8K + prose, N=3 fresh subprocesses per bar)
uv run --locked python bench/run_grid.py --suite both --repeats 3 --out-dir grid_3090 --skip-power-check

# 4. Final engine accuracy & throughput on GSM8K-100
ACC_OUT="results/g4_gsm8k_3090"
mkdir -p "$ACC_OUT"
uv run --locked python eval/gsm8k.py --model ar --engine reference --out "$ACC_OUT"
uv run --locked python eval/gsm8k.py --model ar --engine ours --ours all --packed-qkv --out "$ACC_OUT"
uv run --locked python eval/gsm8k.py --model dllm --engine reference --tau 0.9 --out "$ACC_OUT"
for tau in 1.0 0.9 0.8 0.7; do
  uv run --locked python eval/gsm8k.py --model dllm --engine ours --ours all --packed-qkv --p2 --tau "$tau" --out "$ACC_OUT"
done

echo "Done! Results written to $OPS_OUT, results/grid_3090, and $ACC_OUT."
