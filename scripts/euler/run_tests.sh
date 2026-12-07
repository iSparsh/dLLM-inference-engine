#!/usr/bin/env bash
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=00:30:00
# Run the full CPU + GPU pytest suite on an allocated GPU node (unpacks golden fixtures first).
set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit the job with sbatch from the checkout root}"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi

# shellcheck source=scripts/euler/job_template.sh
source "$REPO_ROOT/scripts/euler/job_template.sh"

euler_init_out_dir run_tests
bash tools/fetch_golden.sh
GOLDEN_CASES="$(find artifacts/golden -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')"

set +e
python -m pytest -q -rs 2>&1 | tee "$OUT_DIR/pytest.log"
PYTEST_RC="${PIPESTATUS[0]}"
set -e

ELAPSED_S="$(euler_elapsed_seconds)"
python - "$OUT_DIR" "$RUN_ID" "$EULER_GPU_NAME" "$GOLDEN_CASES" "$PYTEST_RC" "$ELAPSED_S" <<'PY'
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
log_lines = [l.strip() for l in (out_dir / "pytest.log").read_text().splitlines() if l.strip()]
summary_line = next(
    (line for line in reversed(log_lines) if ("passed" in line or "failed" in line or "error" in line)),
    log_lines[-1] if log_lines else "",
)
info = {
    "run_id": sys.argv[2],
    "gpu": sys.argv[3],
    "golden_cases": int(sys.argv[4]),
    "exit_code": int(sys.argv[5]),
    "elapsed_s": int(sys.argv[6]),
    "pytest_summary": summary_line,
}
(out_dir / "test_summary.json").write_text(json.dumps(info, indent=2) + "\n")
PY

python scripts/euler/summarize_euler.py tests "$OUT_DIR"
exit "$PYTEST_RC"
