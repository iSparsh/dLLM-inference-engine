#!/usr/bin/env bash
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=00:30:00
# Shared bootstrap for Euler Slurm jobs and local GPU verification runs.
# Usage from a job script:
#   source "$REPO_ROOT/scripts/euler/job_template.sh"
set -euo pipefail

EULER_START_EPOCH="$(date +%s)"
export EULER_START_EPOCH

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  cd "${SLURM_SUBMIT_DIR:?Submit the job with sbatch from the checkout root}"
  [[ -f pyproject.toml ]] || { echo "ERROR: Submit with sbatch from the repository root" >&2; exit 1; }

  if ! command -v module >/dev/null 2>&1; then
    for _mod_init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash; do
      if [[ -f "$_mod_init" ]]; then
        set +u
        # shellcheck source=/dev/null
        source "$_mod_init"
        set -u
        break
      fi
    done
  fi
  command -v module >/dev/null 2>&1 || { echo "ERROR: 'module' command unavailable on compute node" >&2; exit 1; }
  set +u
  module load nvidia/cuda/13.0.0
  set -u

  UV_PROJECT_ENVIRONMENT="$HOME/dllm-venv"
  VIRTUAL_ENV="$UV_PROJECT_ENVIRONMENT"
  HF_HOME="$HOME/hf_cache"
  PATH="$UV_PROJECT_ENVIRONMENT/bin:$HOME/.local/bin:$PATH"
  RUN_ID="$SLURM_JOB_ID"
  EULER_LOCAL_MODE=0
  MAX_JOBS="${SLURM_CPUS_PER_TASK:-2}"
  _job_user="${USER:-$(id -un)}"
  _scratch_dir="/scratch/${_job_user}/dllm_ext_${SLURM_JOB_ID}"
  if mkdir -p "$_scratch_dir" 2>/dev/null; then
    TORCH_EXTENSIONS_DIR="$_scratch_dir"
  else
    TORCH_EXTENSIONS_DIR="${TMPDIR:-/tmp}/${_job_user}/dllm_ext_${SLURM_JOB_ID}"
    mkdir -p "$TORCH_EXTENSIONS_DIR"
  fi
  export UV_PROJECT_ENVIRONMENT VIRTUAL_ENV HF_HOME PATH RUN_ID EULER_LOCAL_MODE MAX_JOBS TORCH_EXTENSIONS_DIR
else
  _host="$(hostname -f 2>/dev/null || hostname 2>/dev/null || echo unknown)"
  case "$_host" in
    *euler*)
      echo "ERROR: Do not run jobs directly on an Euler node; submit with: sbatch scripts/euler/<script>.sh" >&2
      exit 1
      ;;
  esac
  if [[ -n "${REPO_ROOT:-}" ]]; then
    cd "$REPO_ROOT"
  elif [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    cd "$SLURM_SUBMIT_DIR"
  fi
  [[ -f pyproject.toml ]] || { echo "ERROR: Run from the repository root (pyproject.toml missing)" >&2; exit 1; }

  UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}"
  VIRTUAL_ENV="$UV_PROJECT_ENVIRONMENT"
  PATH="$UV_PROJECT_ENVIRONMENT/bin:$HOME/.local/bin:$PATH"
  RUN_ID="local-$(date +%Y%m%d-%H%M%S)"
  EULER_LOCAL_MODE=1
  MAX_JOBS="${MAX_JOBS:-2}"
  _job_user="${USER:-$(id -un)}"
  TORCH_EXTENSIONS_DIR="/tmp/${_job_user}/dllm_ext_${RUN_ID}"
  mkdir -p "$TORCH_EXTENSIONS_DIR"
  export UV_PROJECT_ENVIRONMENT VIRTUAL_ENV PATH RUN_ID EULER_LOCAL_MODE MAX_JOBS TORCH_EXTENSIONS_DIR

  if [[ "${EULER_SKIP_POWER_CHECK:-0}" != "1" ]]; then
    if [[ -r /sys/class/power_supply/ACAD/online ]]; then
      _ac="$(cat /sys/class/power_supply/ACAD/online)"
      if [[ "$_ac" != "1" ]]; then
        echo "ERROR: Laptop must be plugged into AC power for timing runs (ACAD/online=$_ac)." >&2
        exit 1
      fi
    fi
    if command -v powerprofilesctl >/dev/null 2>&1; then
      _prof="$(PATH="/usr/bin:/bin" powerprofilesctl get)"
      if [[ "$_prof" != "performance" ]]; then
        echo "ERROR: Power profile must be 'performance' (got '$_prof'). Run: powerprofilesctl set performance" >&2
        exit 1
      fi
    fi
  fi
fi

if command -v nvcc >/dev/null 2>&1; then
  CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
elif [[ -x /opt/cuda/bin/nvcc ]]; then
  CUDA_HOME="/opt/cuda"
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
  CUDA_HOME="/usr/local/cuda"
else
  echo "ERROR: CUDA toolkit (nvcc) not found in PATH, /opt/cuda, or /usr/local/cuda." >&2
  exit 1
fi
export CUDA_HOME

_euler_cleanup_ext() {
  if [[ -n "${TORCH_EXTENSIONS_DIR:-}" ]]; then
    case "$TORCH_EXTENSIONS_DIR" in
      /scratch/*|/tmp/*)
        rm -rf "$TORCH_EXTENSIONS_DIR" 2>/dev/null || true
        ;;
    esac
  fi
}
trap _euler_cleanup_ext EXIT

if [[ "${EULER_ALLOW_ONLINE:-0}" != "1" ]]; then
  HF_HUB_OFFLINE=1
  TRANSFORMERS_OFFLINE=1
  export HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
fi
PYTHONUNBUFFERED=1
export PYTHONUNBUFFERED

if [[ "${EULER_IS_SETUP:-0}" != "1" ]]; then
  if [[ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]]; then
    echo "ERROR: Environment missing at '$UV_PROJECT_ENVIRONMENT'. Run 'sbatch scripts/euler/setup_env.sh' first (or 'uv sync --locked' locally)." >&2
    exit 1
  fi
  if [[ "${EULER_REQUIRE_MODELS:-1}" != "0" ]]; then
    if ! HF_HUB_OFFLINE=1 python - <<'PY' >/dev/null 2>&1
from huggingface_hub import snapshot_download
from dllm.config import MODEL_IDS

for model_id in MODEL_IDS.values():
    snapshot_download(model_id, local_files_only=True)
PY
    then
      echo "ERROR: Cached checkpoints missing for offline run under HF_HOME='${HF_HOME:-$HOME/.cache/huggingface}'. Run 'sbatch scripts/euler/setup_env.sh' (or 'uv run python tools/download_models.py' locally) first." >&2
      exit 1
    fi
  fi
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  EULER_GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo unknown)"
else
  EULER_GPU_NAME="unknown"
fi
export EULER_GPU_NAME

_git_sha="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "=== Job Bootstrap ==="
echo "Host:                 $(hostname)"
echo "GPU:                  $EULER_GPU_NAME"
echo "Run ID:               $RUN_ID (local=$EULER_LOCAL_MODE)"
echo "Git SHA:              $_git_sha"
echo "CUDA_HOME:            $CUDA_HOME"
echo "TORCH_EXTENSIONS_DIR: $TORCH_EXTENSIONS_DIR"
echo "====================="

euler_init_out_dir() {
  local script_name="${1:?script_name required}"
  OUT_SUBDIR="euler/${script_name}/${RUN_ID}"
  OUT_DIR="results/${OUT_SUBDIR}"
  mkdir -p "$OUT_DIR"
  export OUT_DIR OUT_SUBDIR
}

euler_elapsed_seconds() {
  echo "$(( $(date +%s) - EULER_START_EPOCH ))"
}
