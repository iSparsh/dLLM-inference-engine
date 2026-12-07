#!/usr/bin/env bash
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=00:30:00
# One-time environment setup: install uv/venv, cache HF weights, unpack golden fixtures, compile ops, run offline smoke test.
set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit the job with sbatch from the checkout root}"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi

EULER_ALLOW_ONLINE=1
EULER_IS_SETUP=1
EULER_REQUIRE_MODELS=0
EULER_SKIP_POWER_CHECK=1
export EULER_ALLOW_ONLINE EULER_IS_SETUP EULER_REQUIRE_MODELS EULER_SKIP_POWER_CHECK

# shellcheck source=scripts/euler/job_template.sh
source "$REPO_ROOT/scripts/euler/job_template.sh"

euler_init_out_dir setup_env

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh
fi

uv sync --locked --python 3.12
python tools/download_models.py
bash tools/fetch_golden.sh
python -c "from dllm.ops.cuda import load; load()"

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python tools/smoke_test.py | tee "$OUT_DIR/smoke.log"

GOLDEN_CASES="$(find artifacts/golden -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')"
ELAPSED_S="$(euler_elapsed_seconds)"

python - "$OUT_DIR" "$RUN_ID" "$EULER_GPU_NAME" "$CUDA_HOME" "$UV_PROJECT_ENVIRONMENT" "${HF_HOME:-$HOME/.cache/huggingface}" "$GOLDEN_CASES" "$ELAPSED_S" <<'PY'
import json
import platform
import sys
from pathlib import Path

import torch
from dllm.config import MODEL_IDS

out_dir = Path(sys.argv[1])
smoke_lines = [l.strip() for l in (out_dir / "smoke.log").read_text().splitlines() if l.strip()]
info = {
    "run_id": sys.argv[2],
    "gpu": sys.argv[3],
    "cuda_home": sys.argv[4],
    "venv": sys.argv[5],
    "hf_home": sys.argv[6],
    "golden_cases": int(sys.argv[7]),
    "elapsed_s": int(sys.argv[8]),
    "python": platform.python_version(),
    "torch": str(torch.__version__),
    "torch_cuda": str(torch.version.cuda),
    "models": list(MODEL_IDS.values()),
    "smoke_line": smoke_lines[-1] if smoke_lines else "",
}
(out_dir / "setup_info.json").write_text(json.dumps(info, indent=2) + "\n")
PY

python scripts/euler/summarize_euler.py setup "$OUT_DIR"
echo "Setup complete in ${ELAPSED_S}s. Results written to $OUT_DIR"
