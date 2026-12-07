#!/usr/bin/env bash
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=00:45:00
# Submit from the checkout root: sbatch scripts/euler/run_g4_gsm8k_final.sh
source "${SLURM_SUBMIT_DIR:?Submit from the repo root}/scripts/euler/job_template.sh"

REF_OUT="results/g4_gsm8k_euler_ref"
OURS_OUT="results/g4_gsm8k_euler_ours"
mkdir -p "$REF_OUT" "$OURS_OUT"

# Autoregressive baseline and final CUDA-graph + 5-op + packed-QKV engine
python eval/gsm8k.py --model ar --engine reference --out "$REF_OUT"
python eval/gsm8k.py --model ar --engine ours --ours all --packed-qkv --out "$OURS_OUT"

# Final Fast-dLLM v2 engine mix (5 ops + packed QKV + P2) across key thresholds
for tau in 1.0 0.9 0.8 0.7; do
  python eval/gsm8k.py --model dllm --engine ours --ours all --packed-qkv --p2 --tau "$tau" --out "$OURS_OUT"
done
python eval/gsm8k.py --model dllm --engine reference --tau 0.9 --out "$REF_OUT"

python eval/analyze.py "$OURS_OUT"
python eval/analyze.py "$REF_OUT"
