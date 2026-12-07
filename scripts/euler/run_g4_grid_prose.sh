#!/usr/bin/env bash
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=00:45:00
# Submit from the checkout root: sbatch scripts/euler/run_g4_grid_prose.sh
source "${SLURM_SUBMIT_DIR:?Submit from the repo root}/scripts/euler/job_template.sh"

python bench/run_grid.py --suite prose --repeats 3 --out-dir grid_euler --skip-power-check
