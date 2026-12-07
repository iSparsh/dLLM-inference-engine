"""Format self-contained Markdown summaries for Euler job logs from their result files."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.run_grid import format_markdown, summarize_grid  # noqa: E402
from bench.run_step_cost import summarize_step_cost  # noqa: E402
from bench.run_waterfall import print_waterfall_table, summarize_waterfall  # noqa: E402
from dllm.hand_grades import final_grade, load_hand_grades  # noqa: E402
from dllm.results import gpu_family  # noqa: E402
from eval.analyze import (  # noqa: E402
    Run,
    format_p_value,
    mcnemar_p_value,
    paired_counts,
    wilson_interval,
)

KERNEL_BASE_SHAPES: list[tuple[str, list[int]]] = [
    ("add_rmsnorm", [1, 32, 64]),
    ("rope_kv_write", [1, 32, 64]),
    ("silu_mul", [1, 32, 64]),
    ("select_commit", [32]),
    ("block_attention", [1, 32, 64]),
]


def _load_meta_rows(folder: Path) -> list[tuple[dict, list[dict]]]:
    """Load every `<run_id>.meta.json` and matching `<run_id>.jsonl` in `folder`."""
    pairs: list[tuple[dict, list[dict]]] = []
    for meta_path in sorted(folder.glob("*.meta.json")):
        jsonl_path = meta_path.with_name(
            meta_path.name.removesuffix(".meta.json") + ".jsonl"
        )
        if not jsonl_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        rows = [
            json.loads(line)
            for line in jsonl_path.read_text().splitlines()
            if line.strip()
        ]
        pairs.append((meta, rows))
    return pairs


def _format_gpus(metas: list[dict]) -> str:
    gpus = sorted({str(m.get("gpu") or "unknown") for m in metas})
    return ", ".join(gpus) if gpus else "unknown"


def _format_clocks(metas: list[dict]) -> str:
    vals = set()
    for m in metas:
        clocks = m.get("clocks") or {}
        sm, mem = clocks.get("sm_mhz"), clocks.get("mem_mhz")
        if sm is not None and mem is not None:
            vals.add(f"{sm}/{mem} MHz")
    return ", ".join(sorted(vals)) if vals else "—"


def _format_duration(seconds: int | float | None) -> str:
    if seconds is None:
        return "—"
    sec = int(round(float(seconds)))
    return f"{sec // 60}m {sec % 60:02d}s ({sec}s)"


def summarize_setup(out_dir: Path) -> str:
    info = json.loads((out_dir / "setup_info.json").read_text())
    lines = [
        "### Euler Environment Setup Summary",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Job / Run ID | `{info.get('run_id', '—')}` |",
        f"| GPU | `{info.get('gpu', '—')}` |",
        f"| Python / PyTorch | `{info.get('python', '—')}` / `{info.get('torch', '—')}` (CUDA `{info.get('torch_cuda', '—')}`) |",
        f"| CUDA toolkit (`CUDA_HOME`) | `{info.get('cuda_home', '—')}` |",
        f"| Virtualenv (`UV_PROJECT_ENVIRONMENT`) | `{info.get('venv', '—')}` |",
        f"| HF cache (`HF_HOME`) | `{info.get('hf_home', '—')}` |",
        f"| Cached checkpoints verified offline | `{', '.join(info.get('models', []))}` |",
        f"| Extracted golden fixtures | {info.get('golden_cases', '—')} |",
        f"| Smoke test result | `{info.get('smoke_line', '—')}` |",
        f"| Wall time | {_format_duration(info.get('elapsed_s'))} |",
        f"| Output dir | `{out_dir}` |",
    ]
    return "\n".join(lines)


def summarize_tests(out_dir: Path) -> str:
    info = json.loads((out_dir / "test_summary.json").read_text())
    lines = [
        "### GPU Test Suite Summary",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Job / Run ID | `{info.get('run_id', '—')}` |",
        f"| GPU | `{info.get('gpu', '—')}` |",
        f"| Golden fixtures extracted | {info.get('golden_cases', '—')} |",
        f"| Pytest summary | `{info.get('pytest_summary', '—')}` |",
        f"| Exit code | {info.get('exit_code', '—')} |",
        f"| Wall time | {_format_duration(info.get('elapsed_s'))} |",
        f"| Full log | `{out_dir / 'pytest.log'}` |",
    ]
    return "\n".join(lines)


def summarize_kernels(out_dir: Path) -> str:
    pairs = _load_meta_rows(out_dir)
    if not pairs:
        raise ValueError(f"No kernel benchmark result files found under {out_dir}")
    metas = [m for m, _ in pairs]
    rows = [r for _, rlist in pairs for r in rlist]

    by_op: dict[tuple[str, int, int, str], dict] = {}
    for r in rows:
        key = (str(r["op"]), int(r["M"]), int(r["L"]), str(r["implementation"]))
        by_op[key] = r

    lines = [
        "### Kernel Graph Benchmark Summary",
        "",
        f"- Output: `{out_dir}`",
        f"- GPU: `{_format_gpus(metas)}` (clocks: {_format_clocks(metas)})",
        "",
        "#### Operator Comparison (`ours+graph` vs `torch+graph`)",
        "",
        "| Operator | M | L | `ours` (ms) | `ours` GB/s | `torch` (ms) | Speedup vs `torch` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for op_name, m_list in KERNEL_BASE_SHAPES:
        for m in m_list:
            candidates = sorted({int(r["L"]) for r in rows if r["op"] == op_name and int(r["M"]) == m})
            if not candidates:
                continue
            target_L = 128 if 128 in candidates else candidates[0]
            ours_r = by_op.get((op_name, m, target_L, "ours+graph"))
            torch_impl = (
                "torch_full_capacity_reference+graph"
                if op_name == "block_attention"
                else "torch+graph"
            )
            torch_r = by_op.get((op_name, m, target_L, torch_impl))
            ours_ms = f"{ours_r['ms']:.4f}" if ours_r else "—"
            ours_bw = f"{ours_r['GB_per_s']:.1f}" if ours_r else "—"
            torch_ms = f"{torch_r['ms']:.4f}" if torch_r else "—"
            spd = (
                f"{torch_r['ms'] / ours_r['ms']:.2f}x"
                if (ours_r and torch_r and ours_r["ms"] > 0)
                else "—"
            )
            lines.append(
                f"| `{op_name}` | {m} | {target_L} | {ours_ms} | {ours_bw} | {torch_ms} | {spd} |"
            )

    sweep_lengths = sorted({int(r["L"]) for r in rows if r["op"] == "block_attention"})
    if sweep_lengths:
        lines.extend(
            [
                "",
                "#### K2 `block_attention` Context-Length Sweep (ms/layer inside CUDA Graph)",
                "",
                "| M | L | `ours+graph` (ms) | `hf_cat+graph` (ms) | `torch+graph` (ms) | Speedup vs `hf_cat` |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m in (1, 32, 64):
            for L in sweep_lengths:
                ours_r = by_op.get(("block_attention", m, L, "ours+graph"))
                hf_r = by_op.get(("block_attention", m, L, "hf_cat+graph"))
                ref_r = by_op.get(
                    ("block_attention", m, L, "torch_full_capacity_reference+graph")
                )
                if not (ours_r or hf_r or ref_r):
                    continue
                ours_ms = f"{ours_r['ms']:.4f}" if ours_r else "—"
                hf_ms = f"{hf_r['ms']:.4f}" if hf_r else "—"
                ref_ms = f"{ref_r['ms']:.4f}" if ref_r else "—"
                spd = (
                    f"{hf_r['ms'] / ours_r['ms']:.2f}x"
                    if (ours_r and hf_r and ours_r["ms"] > 0)
                    else "—"
                )
                lines.append(f"| {m} | {L} | {ours_ms} | {hf_ms} | {ref_ms} | {spd} |")

    return "\n".join(lines)


def summarize_engine(out_dir: Path) -> str:
    wf_dir = out_dir / "waterfall"
    sc_dir = out_dir / "step_cost"
    cfg_path = out_dir / "run_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    wf_bars = summarize_waterfall(wf_dir)
    wf_bars = [
        replace(b, label="+ P2 Speculative Commit (Final)")
        if b.tag == "all_5_ops_packed_qkv_p2"
        else b
        for b in wf_bars
    ]

    sc_pairs = _load_meta_rows(sc_dir)
    if not sc_pairs:
        raise ValueError(f"No step-cost JSONL found under {sc_dir}")
    sc_metas = [m for m, _ in sc_pairs]
    sc_rows = [r for _, rlist in sc_pairs for r in rlist]
    grouped_sc = summarize_step_cost(sc_rows)

    all_metas = [m for m, _ in _load_meta_rows(wf_dir)] + sc_metas
    lines = [
        "### Engine Waterfall + Step-Cost Summary",
        "",
        f"- Output: `{out_dir}`",
        f"- GPU: `{_format_gpus(all_metas)}` (clocks: {_format_clocks(all_metas)})",
        f"- Config: `prompts={cfg.get('prompts', '—')}`, `repeats={cfg.get('repeats', '—')}`, `tau={cfg.get('tau', '—')}`, `capacity={cfg.get('capacity', '—')}`, `step_cost_iters={cfg.get('iters', '—')}`",
        "",
        "#### Waterfall (`ms/pass` and `tok/s`)",
        "",
    ]

    # Reuse canonical waterfall table formatter via captured stdout helper lines.
    from io import StringIO
    import contextlib

    buf = StringIO()
    with contextlib.redirect_stdout(buf):
        print_waterfall_table(wf_bars)
    lines.append(buf.getvalue().rstrip())

    lines.extend(
        [
            "",
            "#### Step-Cost Sweep (`M = 1..256`, `5 ops + packed QKV`)",
            "",
            "| L | M | Attn Backend | Pass (ms) | cuBLAS Floor (ms) | Break-Even (tok/pass) |",
            "|---:|---:|---|---:|---:|---:|",
        ]
    )
    for L, group in grouped_sc.items():
        for r in group:
            lines.append(
                f"| {L} | {r['M']} | `{r['attention_backend']}` | {r['ms_median']:.3f} | "
                f"{r['cublas_floor_ms']:.3f} | {r['break_even_tok_per_pass']:.3f} |"
            )

    return "\n".join(lines)


def _load_gsm8k_setting_runs(out_dir: Path) -> list[tuple[dict, Run, int]]:
    """Load `(meta, Run, hand_overrides_count)` from `<out_dir>/{ref,ours}`."""
    hand_grades = load_hand_grades()
    loaded: list[tuple[dict, Run, int]] = []
    for sub in ("ref", "ours"):
        folder = out_dir / sub
        if not folder.exists():
            continue
        for meta, rows in _load_meta_rows(folder):
            if not rows:
                raise ValueError(f"{meta.get('run_id')} has no JSONL rows")
            overrides = 0
            graded_rows: dict[str, dict] = {}
            for row in rows:
                g = final_grade(row, hand_grades)
                if g != row["correct"]:
                    overrides += 1
                graded_rows[row["prompt_id"]] = {**row, "correct": g}
            run = Run(
                model=meta["model"],
                tau=meta.get("tau"),
                commit_rule=None,
                gpu=str(meta.get("gpu") or "unknown"),
                engine=str(meta["engine"]),
                max_new_tokens=int(meta["max_new_tokens"]),
                rows=graded_rows,
            )
            loaded.append((meta, run, overrides))
    return loaded


def summarize_gsm8k(out_dir: Path) -> str:
    subset_path = out_dir / "subset.json"
    subset = json.loads(subset_path.read_text()) if subset_path.exists() else {}
    expected_ids = subset.get("problem_ids")
    items = _load_gsm8k_setting_runs(out_dir)
    if not items:
        raise ValueError(f"No GSM8K runs found under {out_dir}")

    families = {gpu_family(run.gpu) for _, run, _ in items}
    if len(families) > 1:
        raw_gpus = sorted({run.gpu for _, run, _ in items})
        raise ValueError(f"Incompatible GPU families across runs: {raw_gpus}")

    if expected_ids is not None:
        expected_set = set(expected_ids)
        for meta, run, _ in items:
            if set(run.rows) != expected_set:
                raise ValueError(
                    f"Run {meta.get('run_id')} problem IDs do not match subset.json"
                )

    def sort_key(item: tuple[dict, Run, int]) -> tuple[int, int]:
        run = item[1]
        return (0 if run.model == "dllm" else 1, 0 if run.engine == "reference" else 1)

    items.sort(key=sort_key)
    by_key = {(run.model, run.engine): (meta, run) for meta, run, _ in items}
    metas = [m for m, _, _ in items]

    lines = [
        "### Seeded GSM8K Subset Summary",
        "",
        f"- Output: `{out_dir}`",
        f"- GPU(s): `{_format_gpus(metas)}` (clocks: {_format_clocks(metas)})",
        f"- Subset: `seed={subset.get('seed', '—')}`, `n={subset.get('n', len(items[0][1].rows))}`, `tau={subset.get('tau', '—')}`, `max_new_tokens={subset.get('max_new_tokens', '—')}`",
    ]
    if expected_ids:
        lines.append(f"- Problem IDs (`{len(expected_ids)}`): `{', '.join(expected_ids)}`")

    lines.extend(
        [
            "",
            "| Setting | GPU | Correct | Accuracy (95% Wilson CI) | Hand Overrides | Tokens | Passes | tok/pass | tok/s | s/problem |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for meta, run, overrides in items:
        n_prob = len(run.rows)
        low, high = wilson_interval(run.correct, n_prob)
        toks = sum(int(r["gen_tokens"]) for r in run.rows.values())
        passes = sum(int(r["passes"]) for r in run.rows.values())
        ms_tot = sum(float(r["ms_total"]) for r in run.rows.values())
        tps = 1000.0 * toks / ms_tot if ms_tot > 0 else 0.0
        name = (
            f"dLLM ({'HF Ref' if run.engine == 'reference' else 'Ours all+packed+p2'}, τ={run.tau})"
            if run.model == "dllm"
            else f"AR ({'HF Ref' if run.engine == 'reference' else 'Ours all+packed'})"
        )
        lines.append(
            f"| {name} | `{meta.get('gpu', '—')}` | {run.correct}/{n_prob} | "
            f"{run.accuracy:.1%} ({low:.1%}–{high:.1%}) | {overrides} | "
            f"{toks} | {passes} | {toks / passes:.2f} | {tps:.2f} | {run.seconds_per_problem:.2f} |"
        )

    pairs_to_compare = [
        ("dLLM Ours vs dLLM Ref", ("dllm", "ours"), ("dllm", "reference"), True),
        ("AR Ours vs AR Ref", ("ar", "ours"), ("ar", "reference"), True),
        ("dLLM Ours vs AR Ours", ("dllm", "ours"), ("ar", "ours"), False),
        ("dLLM Ref vs AR Ref", ("dllm", "reference"), ("ar", "reference"), False),
    ]
    lines.extend(
        [
            "",
            "#### Paired Agreement (McNemar Exact)",
            "",
            "| Comparison | Exact Token Match | Both Right | Only A Right | Only B Right | Both Wrong | McNemar p |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for title, key_a, key_b, same_model in pairs_to_compare:
        if key_a not in by_key or key_b not in by_key:
            continue
        _, run_a = by_key[key_a]
        _, run_b = by_key[key_b]
        counts = paired_counts(run_a, run_b)
        p_val = mcnemar_p_value(counts.only_setting_right, counts.only_baseline_right)
        if same_model:
            exact = sum(
                1
                for pid, row_a in run_a.rows.items()
                if row_a["token_ids"] == run_b.rows[pid]["token_ids"]
            )
            exact_str = f"{exact}/{len(run_a.rows)}"
        else:
            exact_str = "—"
        lines.append(
            f"| {title} | {exact_str} | {counts.both_right} | "
            f"{counts.only_setting_right} | {counts.only_baseline_right} | "
            f"{counts.both_wrong} | {format_p_value(p_val)} |"
        )

    return "\n".join(lines)


def summarize_grid_dir(out_dir: Path) -> str:
    pairs = _load_meta_rows(out_dir)
    if not pairs:
        raise ValueError(f"No grid result files found under {out_dir}")
    metas = [m for m, _ in pairs]
    summaries = summarize_grid(out_dir)
    lines = [
        "### Benchmark Grid Summary",
        "",
        f"- Output: `{out_dir}`",
        f"- GPU(s): `{_format_gpus(metas)}` (clocks: {_format_clocks(metas)})",
        "",
        format_markdown(summaries).rstrip(),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    for name in ("setup", "tests", "kernels", "engine", "gsm8k", "grid"):
        sp = sub.add_parser(name)
        sp.add_argument("out_dir", type=Path)
    args = parser.parse_args()

    dispatch = {
        "setup": summarize_setup,
        "tests": summarize_tests,
        "kernels": summarize_kernels,
        "engine": summarize_engine,
        "gsm8k": summarize_gsm8k,
        "grid": summarize_grid_dir,
    }
    print(dispatch[args.kind](args.out_dir))


if __name__ == "__main__":
    main()
