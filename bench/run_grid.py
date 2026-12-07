"""Run the G4 end-to-end latency/throughput benchmark grid via bench/bench_generate.py.

Evaluates {dLLM (ours all+packed+P2, HF reference)} across tau in {1.0, 0.9, 0.7}
plus {AR (ours all+packed, HF reference)} on fixed prompt suites (gsm8k, prose).
Each configuration runs in fresh subprocesses across N repeats to avoid VRAM/allocator drift.

Usage:
  uv run python bench/run_grid.py --suite gsm8k --repeats 3 --out-dir grid_4060
  uv run python bench/run_grid.py --suite prose --repeats 3 --out-dir grid_4060
  uv run python bench/run_grid.py --summarize-only --out-dir grid_4060
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from dllm.results import check_power, gpu_family

GRID_SPECS = [
    ("dllm_ref_tau1.0", "dllm", "reference", 1.0, False, False),
    ("dllm_ref_tau0.9", "dllm", "reference", 0.9, False, False),
    ("dllm_ref_tau0.7", "dllm", "reference", 0.7, False, False),
    ("dllm_ours_tau1.0", "dllm", "ours", 1.0, True, True),
    ("dllm_ours_tau0.9", "dllm", "ours", 0.9, True, True),
    ("dllm_ours_tau0.7", "dllm", "ours", 0.7, True, True),
    ("ar_ref", "ar", "reference", None, False, False),
    ("ar_ours", "ar", "ours", None, True, False),
]

SUITE_FILES = {
    "gsm8k": "eval/gsm8k_100.jsonl",
    "prose": "eval/prose_prompts.jsonl",
}


@dataclass
class GridSummary:
    suite: str
    tag: str
    model: str
    engine: str
    tau: float | None
    packed_qkv: bool
    p2: bool
    repeats: int
    total_tokens: int
    total_passes: int
    median_ms_total: float
    median_ms_per_pass: float
    median_tok_per_s: float
    min_tok_per_s: float
    max_tok_per_s: float
    tokens_per_pass: float
    p2_hits: int
    p2_attempts: int
    p2_hit_rate: float | None


def check_laptop_power(skip: bool) -> None:
    """Enforce AC mains and performance profile on laptops unless --skip-power-check."""
    check_power(skip=skip, require_ac=False)


def build_bench_cmd(
    *,
    suite: str,
    label: str,
    model: str,
    engine: str,
    tau: float | None,
    packed_qkv: bool,
    p2: bool,
    repeat: int,
    prompts: int,
    max_new_tokens: int,
    capacity: int,
    out_dir: str,
) -> list[str]:
    """Construct the fresh-process bench/bench_generate.py command line."""
    cmd = [
        sys.executable,
        "bench/bench_generate.py",
        "--model",
        model,
        "--engine",
        engine,
        "--prompts-file",
        SUITE_FILES[suite],
        "--prompt-kind",
        suite,
        "--prompts",
        str(prompts),
        "--max-new-tokens",
        str(max_new_tokens),
        "--capacity",
        str(capacity),
        "--tag",
        f"{suite}__{label}",
        "--repeat",
        str(repeat),
        "--out-dir",
        out_dir,
    ]
    if tau is not None:
        cmd += ["--tau", str(tau)]
    if engine == "ours":
        cmd += ["--ours", "all"]
    if packed_qkv:
        cmd += ["--packed-qkv"]
    if p2:
        cmd += ["--p2"]
    return cmd


def load_runs(out_dir: Path) -> list[tuple[dict, list[dict]]]:
    """Load all (meta, rows) pairs from a results/<out_dir> directory sorted by mtime."""
    if not out_dir.exists():
        return []
    metas = sorted(out_dir.glob("*.meta.json"), key=lambda p: p.stat().st_mtime)
    loaded: list[tuple[dict, list[dict]]] = []
    for meta_path in metas:
        jsonl_path = meta_path.with_name(meta_path.name.removesuffix(".meta.json") + ".jsonl")
        if not jsonl_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
        if rows:
            loaded.append((meta, rows))
    return loaded


def summarize_grid(out_dir: Path) -> list[GridSummary]:
    """Aggregate repeat runs per (suite, tag), deduplicating to the latest run per repeat."""
    runs = load_runs(out_dir)
    # Deduplicate by (suite, tag, repeat) when repeat is set, keeping the latest run.
    by_key: dict[tuple[str, str, int | str], tuple[dict, list[dict]]] = {}
    for idx, (meta, rows) in enumerate(runs):
        tag = meta.get("tag")
        if not tag:
            continue
        suite = meta.get("suite") or ("prose" if str(tag).startswith("prose__") else "gsm8k")
        rep = meta.get("repeat")
        rep_key: int | str = int(rep) if rep is not None else f"__none_{idx}"
        by_key[(suite, str(tag), rep_key)] = (meta, rows)

    grouped: dict[tuple[str, str], list[tuple[dict, list[dict]]]] = {}
    for (suite, tag, _), item in by_key.items():
        grouped.setdefault((suite, tag), []).append(item)

    summaries: list[GridSummary] = []
    spec_order = {spec[0]: idx for idx, spec in enumerate(GRID_SPECS)}

    def sort_key(st: tuple[str, str]) -> tuple[int, int, str]:
        suite, tag = st
        short = tag.split("__", 1)[1] if "__" in tag else tag
        return (0 if suite == "gsm8k" else 1, spec_order.get(short, 99), tag)

    for suite, tag in sorted(grouped, key=sort_key):
        items = grouped[(suite, tag)]
        ref_meta, ref_rows = items[0]
        ref_ids = tuple(str(r["prompt_id"]) for r in ref_rows if "prompt_id" in r)
        for meta, rows in items[1:]:
            ids = tuple(str(r["prompt_id"]) for r in rows if "prompt_id" in r)
            if len(rows) != len(ref_rows) or (ids and ref_ids and ids != ref_ids):
                raise ValueError(f"{tag}: repeat prompt slice mismatch")
            for field in ("tau", "max_new_tokens", "capacity", "gpu"):
                ref_val, val = ref_meta.get(field), meta.get(field)
                cmp_ref = gpu_family(ref_val) if field == "gpu" else ref_val
                cmp_val = gpu_family(val) if field == "gpu" else val
                if cmp_val != cmp_ref:
                    raise ValueError(
                        f"{tag}: repeat {field} mismatch ({ref_val!r} vs {val!r})"
                    )
        repeat_tok_s: list[float] = []
        repeat_ms: list[float] = []
        repeat_ms_pass: list[float] = []
        repeat_tokens: list[int] = []
        repeat_passes: list[int] = []
        repeat_p2_hits: list[int] = []
        repeat_p2_att: list[int] = []
        sample_meta = items[-1][0]
        for _, rows in items:
            toks = sum(int(r["gen_tokens"]) for r in rows)
            passes = sum(int(r["passes"]) for r in rows)
            ms = sum(float(r["ms_total"]) for r in rows)
            repeat_tokens.append(toks)
            repeat_passes.append(passes)
            repeat_ms.append(ms)
            repeat_ms_pass.append(ms / passes)
            repeat_tok_s.append(toks * 1000.0 / ms)
            repeat_p2_hits.append(sum(int(r.get("p2_hits", 0)) for r in rows))
            repeat_p2_att.append(sum(int(r.get("p2_attempts", 0)) for r in rows))

        med_toks = int(round(statistics.median(repeat_tokens)))
        med_passes = int(round(statistics.median(repeat_passes)))
        tot_p2_hits = int(round(statistics.median(repeat_p2_hits)))
        tot_p2_att = int(round(statistics.median(repeat_p2_att)))
        summaries.append(
            GridSummary(
                suite=suite,
                tag=tag,
                model=str(sample_meta["model"]),
                engine=str(sample_meta["engine"]),
                tau=sample_meta.get("tau"),
                packed_qkv=bool(sample_meta.get("packed_qkv", False)),
                p2=bool(sample_meta.get("p2", False)),
                repeats=len(items),
                total_tokens=med_toks,
                total_passes=med_passes,
                median_ms_total=round(statistics.median(repeat_ms), 2),
                median_ms_per_pass=round(statistics.median(repeat_ms_pass), 3),
                median_tok_per_s=round(statistics.median(repeat_tok_s), 2),
                min_tok_per_s=round(min(repeat_tok_s), 2),
                max_tok_per_s=round(max(repeat_tok_s), 2),
                tokens_per_pass=round(med_toks / med_passes, 3),
                p2_hits=tot_p2_hits,
                p2_attempts=tot_p2_att,
                p2_hit_rate=(round(tot_p2_hits / tot_p2_att, 4) if tot_p2_att else None),
            )
        )
    return summaries


def format_markdown(summaries: list[GridSummary]) -> str:
    """Render a compact Markdown summary table across suites."""
    lines = [
        "| Suite | Setting | Model | Engine | tau | Repeats | Tokens | Passes | tok/pass | ms/pass | Median tok/s (range) | P2 hit rate |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for s in summaries:
        tau_s = f"{s.tau:.1f}" if s.tau is not None else "-"
        p2_s = f"{s.p2_hit_rate * 100:.1f}%" if s.p2_hit_rate is not None else "-"
        short = s.tag.split("__", 1)[1] if "__" in s.tag else s.tag
        rng = f"{s.median_tok_per_s:.2f} ({s.min_tok_per_s:.2f}–{s.max_tok_per_s:.2f})"
        lines.append(
            f"| {s.suite} | `{short}` | {s.model} | {s.engine} | {tau_s} | {s.repeats} | "
            f"{s.total_tokens} | {s.total_passes} | {s.tokens_per_pass:.3f} | "
            f"{s.median_ms_per_pass:.3f} | {rng} | {p2_s} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", choices=["gsm8k", "prose", "both"], default="gsm8k")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--prompts", type=int, default=10)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--capacity", type=int, default=1024)
    p.add_argument("--out-dir", default="grid_4060")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--skip-power-check", action="store_true")
    a = p.parse_args()

    out_path = Path("results") / a.out_dir
    out_path.mkdir(parents=True, exist_ok=True)

    if not a.summarize_only:
        suites = ["gsm8k", "prose"] if a.suite == "both" else [a.suite]
        env = dict(os.environ)
        env.setdefault("CUDA_HOME", "/opt/cuda")
        for suite in suites:
            for label, model, engine, tau, packed_qkv, p2 in GRID_SPECS:
                for repeat in range(1, a.repeats + 1):
                    check_laptop_power(a.skip_power_check)
                    cmd = build_bench_cmd(
                        suite=suite,
                        label=label,
                        model=model,
                        engine=engine,
                        tau=tau,
                        packed_qkv=packed_qkv,
                        p2=p2,
                        repeat=repeat,
                        prompts=a.prompts,
                        max_new_tokens=a.max_new_tokens,
                        capacity=a.capacity,
                        out_dir=a.out_dir,
                    )
                    print(f"==> Running [{suite}] {label} repeat {repeat}/{a.repeats}", flush=True)
                    subprocess.run(cmd, check=True, env=env)

    summaries = summarize_grid(out_path)
    (out_path / "summary.json").write_text(
        json.dumps([asdict(s) for s in summaries], indent=2) + "\n"
    )
    print("\n" + format_markdown(summaries))


if __name__ == "__main__":
    main()
