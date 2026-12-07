"""Run the G2 ablation waterfall: eight bars, each repeated in a fresh subprocess.

Every bar is one `bench/bench_generate.py` invocation, so a bar cannot inherit CUDA
state, captured graphs or allocator behaviour from the bar before it. The runner writes
the same `results/<out-dir>/<run_id>.{meta.json,jsonl}` layout as the rest of the
project, then summarizes the repeats with `load_waterfall_runs` and
`summarize_waterfall`. The plotting scripts import those helpers directly.

  uv run python bench/run_waterfall.py --prompts 10 --repeats 3
  uv run python bench/run_waterfall.py --summarize-only
"""

import argparse
import json
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dllm.results import ac_online, check_power, gpu_family, power_profile

# Canonical order of the eight G2 ablation bars: (key, label, bench_generate args).
WATERFALL_BARS: list[tuple[str, str, list[str]]] = [
    ("reference", "Reference (HF)", ["--engine", "reference", "--model", "dllm"]),
    (
        "stage1_graphs",
        "Stage-1 Graphs (stock)",
        ["--engine", "ours", "--model", "dllm", "--bucket", "256"],
    ),
    (
        "k1_silu",
        "+ K1 + SiLU·mul",
        [
            "--engine",
            "ours",
            "--model",
            "dllm",
            "--ours",
            "select_commit,silu_mul",
            "--bucket",
            "256",
        ],
    ),
    (
        "k1_silu_rope",
        "+ RoPE/KV write",
        [
            "--engine",
            "ours",
            "--model",
            "dllm",
            "--ours",
            "select_commit,silu_mul,rope_kv_write",
            "--bucket",
            "256",
        ],
    ),
    (
        "k1_silu_rope_k2_bucketed",
        "+ K2 v3 (bucket 256)",
        [
            "--engine",
            "ours",
            "--model",
            "dllm",
            "--ours",
            "select_commit,silu_mul,rope_kv_write,block_attention",
            "--bucket",
            "256",
        ],
    ),
    (
        "k1_silu_rope_k2",
        "+ K2 v3 (no buckets)",
        [
            "--engine",
            "ours",
            "--model",
            "dllm",
            "--ours",
            "select_commit,silu_mul,rope_kv_write,block_attention",
        ],
    ),
    (
        "all_5_ops",
        "+ add_rmsnorm (all 5 ops)",
        [
            "--engine",
            "ours",
            "--model",
            "dllm",
            "--ours",
            "select_commit,silu_mul,rope_kv_write,block_attention,add_rmsnorm",
        ],
    ),
    (
        "all_5_ops_packed_qkv",
        "+ packed QKV",
        [
            "--engine",
            "ours",
            "--model",
            "dllm",
            "--ours",
            "select_commit,silu_mul,rope_kv_write,block_attention,add_rmsnorm",
            "--packed-qkv",
        ],
    ),
]

LABELS = {tag: label for tag, label, _ in WATERFALL_BARS}
ORDER = {tag: index for index, (tag, _, _) in enumerate(WATERFALL_BARS)}


@dataclass(frozen=True)
class RunSummary:
    tag: str
    repeat: int
    ms_per_pass: float
    tok_per_s: float
    total_ms: float
    total_passes: int
    total_tokens: int
    prompt_count: int
    prompt_ids: tuple[str, ...]
    tau: float | None
    max_new_tokens: int | None
    capacity: int | None
    captures: object
    bucket: int | None
    packed_qkv: bool
    sm_mhz: int | None
    mem_mhz: int | None
    gpu: str
    jsonl_path: Path


@dataclass(frozen=True)
class BarSummary:
    tag: str
    label: str
    n: int
    median_ms_per_pass: float
    min_ms_per_pass: float
    max_ms_per_pass: float
    median_tok_per_s: float
    median_passes: float
    captures: object
    bucket: int | None
    gpu: str
    sm_mhz: int | None
    mem_mhz: int | None
    jsonl_paths: list[str]


def rows_path_for(meta_path: Path) -> Path:
    """`<run_id>.meta.json` pairs with `<run_id>.jsonl`."""
    return meta_path.with_name(meta_path.name.removesuffix(".meta.json") + ".jsonl")


def load_waterfall_runs(folder: Path) -> list[RunSummary]:
    """Read every tagged run in `folder`, aggregating each JSONL into one summary."""
    folder = Path(folder)
    runs: list[RunSummary] = []
    for meta_path in sorted(folder.glob("*.meta.json")):
        meta = json.loads(meta_path.read_text())
        tag = meta.get("tag")
        if not tag:
            continue
        path = rows_path_for(meta_path)
        if not path.exists():
            continue
        rows = [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]
        if not rows:
            continue
        total_ms = sum(row["ms_total"] for row in rows)
        total_passes = sum(row["passes"] for row in rows)
        total_tokens = sum(row["gen_tokens"] for row in rows)
        if total_ms <= 0 or total_passes <= 0:
            continue
        clocks = meta.get("clocks") or {}
        prompt_ids = tuple(str(row["prompt_id"]) for row in rows if "prompt_id" in row)
        runs.append(
            RunSummary(
                tag=tag,
                repeat=int(meta.get("repeat") or 0),
                ms_per_pass=total_ms / total_passes,
                tok_per_s=1000.0 * total_tokens / total_ms,
                total_ms=total_ms,
                total_passes=total_passes,
                total_tokens=total_tokens,
                prompt_count=len(rows),
                prompt_ids=prompt_ids,
                tau=meta.get("tau"),
                max_new_tokens=meta.get("max_new_tokens"),
                capacity=meta.get("capacity"),
                captures=meta.get("captures", meta.get("graphs")),
                bucket=meta.get("bucket"),
                packed_qkv=bool(meta.get("packed_qkv", False)),
                sm_mhz=clocks.get("sm_mhz"),
                mem_mhz=clocks.get("mem_mhz"),
                gpu=meta.get("gpu") or "unknown",
                jsonl_path=path,
            )
        )
    return sorted(
        runs,
        key=lambda run: (ORDER.get(run.tag, len(ORDER)), run.tag, run.repeat, str(run.jsonl_path)),
    )


def _validate_group(tag: str, group: list[RunSummary]) -> list[RunSummary]:
    """Deduplicate positive repeat numbers cleanly and enforce identical settings within a bar."""
    deduped: list[RunSummary] = []
    by_repeat: dict[int, RunSummary] = {}
    for run in sorted(group, key=lambda r: (r.jsonl_path.stat().st_mtime, str(r.jsonl_path))):
        if run.repeat > 0:
            by_repeat[run.repeat] = run
        else:
            deduped.append(run)
    if by_repeat:
        deduped = [*[by_repeat[k] for k in sorted(by_repeat)], *deduped]
    ref = deduped[0]
    for run in deduped[1:]:
        if run.prompt_count != ref.prompt_count or (
            run.prompt_ids and ref.prompt_ids and run.prompt_ids != ref.prompt_ids
        ):
            raise ValueError(f"{tag}: repeat prompt slice mismatch")
        for field in ("tau", "max_new_tokens", "capacity", "gpu"):
            ref_val, run_val = getattr(ref, field), getattr(run, field)
            cmp_ref = gpu_family(ref_val) if field == "gpu" else ref_val
            cmp_run = gpu_family(run_val) if field == "gpu" else run_val
            if cmp_ref != cmp_run:
                raise ValueError(
                    f"{tag}: repeat {field} mismatch ({ref_val!r} vs {run_val!r})"
                )
    return deduped


def summarize_waterfall(folder: Path) -> list[BarSummary]:
    """Median and spread across repeats for every bar, canonical bars first."""
    runs = load_waterfall_runs(folder)
    if not runs:
        raise ValueError(f"No tagged runs in {folder}.")
    grouped: dict[str, list[RunSummary]] = {}
    for run in runs:
        grouped.setdefault(run.tag, []).append(run)
    tags = sorted(grouped, key=lambda tag: (ORDER.get(tag, len(ORDER)), tag))
    summaries = []
    for tag in tags:
        group = _validate_group(tag, grouped[tag])
        ms = [run.ms_per_pass for run in group]
        tok = [run.tok_per_s for run in group]
        passes = [run.total_passes for run in group]
        first = group[0]
        summaries.append(
            BarSummary(
                tag=tag,
                label=LABELS.get(tag, tag),
                n=len(group),
                median_ms_per_pass=statistics.median(ms),
                min_ms_per_pass=min(ms),
                max_ms_per_pass=max(ms),
                median_tok_per_s=statistics.median(tok),
                median_passes=statistics.median(passes),
                captures=first.captures,
                bucket=first.bucket,
                gpu=first.gpu,
                sm_mhz=first.sm_mhz,
                mem_mhz=first.mem_mhz,
                jsonl_paths=[str(run.jsonl_path) for run in group],
            )
        )
    return summaries


def format_captures(captures: object) -> str:
    if captures is None:
        return "—"
    if isinstance(captures, bool):
        return "yes" if captures else "no"
    return str(captures)


def print_waterfall_table(summaries: list[BarSummary]) -> None:
    """Print a Markdown table of the waterfall bars."""
    print(
        "| Stage | N | Median ms/pass | Spread (min–max) | Median tok/s "
        "| Passes | Captures | Bucket | Clocks | Result files |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for bar in summaries:
        if bar.sm_mhz is not None and bar.mem_mhz is not None:
            clocks = f"{bar.sm_mhz}/{bar.mem_mhz} MHz"
        else:
            clocks = "—"
        files = ", ".join(Path(path).name for path in bar.jsonl_paths)
        print(
            f"| {bar.label} | {bar.n} "
            f"| {bar.median_ms_per_pass:.2f} "
            f"| {bar.min_ms_per_pass:.2f}–{bar.max_ms_per_pass:.2f} "
            f"| {bar.median_tok_per_s:.1f} "
            f"| {bar.median_passes:.0f} "
            f"| {format_captures(bar.captures)} "
            f"| {bar.bucket if bar.bucket is not None else '—'} "
            f"| {clocks} | {files} |"
        )


def check_power_hygiene() -> None:
    """Fail early unless the performance profile is active on AC power."""
    check_power(skip=False, require_ac=True)


def run_bars(args: argparse.Namespace, bars: list[tuple[str, str, list[str]]]) -> None:
    for repeat in range(1, args.repeats + 1):
        for tag, _, extra_args in bars:
            command = [
                sys.executable,
                "bench/bench_generate.py",
                *extra_args,
                "--prompts",
                str(args.prompts),
                "--tau",
                str(args.tau),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--capacity",
                str(args.capacity),
                "--tag",
                tag,
                "--repeat",
                str(repeat),
                "--out-dir",
                args.out_dir,
            ]
            print(f"[repeat {repeat}/{args.repeats}] {' '.join(command[1:])}", flush=True)
            subprocess.run(command, check=True, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--prompts", type=int, default=10)
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--capacity", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--bars",
        default="",
        help="comma-separated bar keys to run a subset (default: all)",
    )
    parser.add_argument(
        "--out-dir",
        default="waterfall",
        help="experiment folder under results/",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="skip the runs and summarize an existing results folder",
    )
    parser.add_argument(
        "--allow-any-power",
        action="store_true",
        help="skip the strict AC + performance-profile check",
    )
    args = parser.parse_args()

    folder = ROOT / "results" / args.out_dir
    if not args.summarize_only:
        if not args.allow_any_power:
            check_power_hygiene()
        selected = [key.strip() for key in args.bars.split(",") if key.strip()]
        known = {tag for tag, _, _ in WATERFALL_BARS}
        unknown = sorted(set(selected) - known)
        if unknown:
            parser.error(f"Unknown bar key(s): {', '.join(unknown)}")
        bars = (
            [bar for bar in WATERFALL_BARS if bar[0] in selected]
            if selected
            else list(WATERFALL_BARS)
        )
        run_bars(args, bars)

    print_waterfall_table(summarize_waterfall(folder))


if __name__ == "__main__":
    main()
