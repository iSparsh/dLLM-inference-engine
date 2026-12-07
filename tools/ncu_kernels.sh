#!/usr/bin/env bash
# Deferred post-reboot Nsight Compute (ncu) roofline profiling for all five CUDA kernels.
#
# Usage (from repository root after reboot enables RmProfilingAdminOnly=0):
#   tools/ncu_kernels.sh
#
# Writes raw .ncu-rep reports to gitignored artifacts/ncu/ and exports CSV metric tables
# to results/ncu/<kernel>.csv (commit the CSVs; never commit .ncu-rep).
set -euo pipefail
cd "$(dirname "$0")/.."

command -v ncu >/dev/null 2>&1 || {
  echo "error: ncu not found on PATH" >&2
  exit 1
}
[[ -x .venv/bin/python ]] || {
  echo "error: .venv/bin/python missing; run 'uv sync --locked' first" >&2
  exit 1
}

profile=$(powerprofilesctl get 2>/dev/null || echo "unknown")
if [[ "$profile" != "performance" ]]; then
  echo "error: power profile is '$profile' (expected 'performance')" >&2
  exit 1
fi

ac_ok=0
for supply in /sys/class/power_supply/*; do
  [[ -d "$supply" ]] || continue
  if [[ -r "$supply/type" && "$(cat "$supply/type")" == "Mains" ]]; then
    if [[ -r "$supply/online" && "$(cat "$supply/online")" == "1" ]]; then
      ac_ok=1
      break
    fi
  fi
done
if [[ "$ac_ok" != "1" ]]; then
  echo "error: laptop is not on AC mains power; plug in before profiling" >&2
  exit 1
fi

if [[ -r /proc/driver/nvidia/params ]]; then
  if grep -qE '^RmProfilingAdminOnly:\s*1\b' /proc/driver/nvidia/params; then
    echo "error: RmProfilingAdminOnly is 1; reboot first so GPU performance counters take effect." >&2
    exit 1
  fi
fi

mkdir -p artifacts/ncu results/ncu

# Ensure the CUDA extension is compiled before invoking ncu.
CUDA_HOME="${CUDA_HOME:-/opt/cuda}" .venv/bin/python -c "from dllm.ops import cuda; cuda.load()"

profile_one() {
  local name="$1"
  local kregex="$2"
  local skip="$3"
  local count="$4"
  shift 4
  local rep="artifacts/ncu/${name}"
  local csv="results/ncu/${name}.csv"
  echo "=== Profiling ${name} (kregex=${kregex}, skip=${skip}, count=${count}) ==="
  CUDA_HOME="${CUDA_HOME:-/opt/cuda}" ncu --set full --force-overwrite \
    -k "regex:${kregex}" --launch-skip "${skip}" --launch-count "${count}" \
    --cache-control none -o "$rep" \
    .venv/bin/python bench/bench_op.py "$@" --iters 3
  # Newer ncu versions write compressed .ncu-repz reports; accept either.
  local repfile="${rep}.ncu-rep"
  [[ -f "$repfile" ]] || repfile="${rep}.ncu-repz"
  ncu --import "$repfile" --csv --page details > "$csv"
  echo "Exported CSV: $csv"
  .venv/bin/python - "$csv" <<'PY'
import csv, sys
path = sys.argv[1]
wanted = (
    "Duration",
    "Memory Throughput",
    "DRAM Throughput",
    "Achieved Occupancy",
    "Compute (SM) Throughput",
    "Stall",
)
with open(path, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        metric = row.get("Metric Name", "")
        if any(w in metric for w in wanted):
            kname = row.get("Kernel Name", "")[:60]
            val = row.get("Metric Value", "")
            unit = row.get("Metric Unit", "")
            print(f"  {kname:60s} | {metric}: {val} {unit}")
PY
}

profile_one k2_block_attention 'block_attention|k2_combine' 2 2 --op block_attention --backend ours --m 32 --L 1024
profile_one k1_select_commit   '(partial|merge|candidate|commit)_kernel' 4 4 --op select_commit   --backend ours --m 32
profile_one k3_rope_kv_write   'rope_kv_write_kernel' 1 1 --op rope_kv_write   --backend ours --m 32
profile_one k3_add_rmsnorm     'rms_(kernel|vec)' 1 1 --op add_rmsnorm     --backend ours --m 32
profile_one k3_silu_mul        'silu_(mul_kernel|vec)' 1 1 --op silu_mul        --backend ours --m 32

# K2 reads a KV cache that the weight stream evicts from L2 in the real engine, so also
# profile it with caches flushed (--cache-control all) at short and long context.
for L in 1024 4096; do
  CUDA_HOME="${CUDA_HOME:-/opt/cuda}" ncu --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --force-overwrite -k 'regex:block_attention|k2_combine' --launch-skip 2 --launch-count 2 \
    --cache-control all -o "artifacts/ncu/k2_cold_L${L}" \
    .venv/bin/python bench/bench_op.py --op block_attention --backend ours --m 32 --L "$L" --iters 3
  cold="artifacts/ncu/k2_cold_L${L}.ncu-rep"
  [[ -f "$cold" ]] || cold="${cold}z"
  ncu --import "$cold" --csv --page details > "results/ncu/k2_block_attention_cold_L${L}.csv"
done

echo "Done. Raw reports in artifacts/ncu/ (*.ncu-rep or *.ncu-repz); CSV summaries in results/ncu/*.csv."
