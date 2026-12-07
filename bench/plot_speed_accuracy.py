"""Plot GSM8K-100 accuracy (with 95% Wilson CI) vs end-to-end throughput on RTX 4060.

Reuses `eval.analyze.load_run`, `eval.analyze.wilson_interval`, and
`dllm.hand_grades.load_hand_grades` across g2/g3/g4 result directories so HF Reference,
dLLM Ours (5-op + Packed + P2), AR Reference, and AR Ours appear on one Pareto chart.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dllm.hand_grades import load_hand_grades
from eval.analyze import load_run, wilson_interval


def _collect_points(dirs: list[Path]) -> list[dict]:
    """Load GSM8K-100 runs and tag their series for plotting."""
    hand_grades = load_hand_grades()
    # Keep latest run per (series, tau) if multiple runs exist.
    selected: dict[tuple[str, float | None], dict] = {}
    meta_paths: list[Path] = []
    for d in dirs:
        if d.exists():
            meta_paths.extend(d.glob("*.meta.json"))
    entries: list[tuple[str, str, Path, dict]] = []
    for meta_path in sorted(meta_paths, key=lambda p: p.name):
        meta = json.loads(meta_path.read_text())
        entries.append((meta.get("git_sha") or "", meta_path.name, meta_path, meta))
    for _, _, meta_path, meta in sorted(entries, key=lambda item: (item[0], item[1])):
        if meta.get("stable_guess") is not None or meta.get("look_ahead") is not None:
            continue
        model = meta.get("model")
        engine = meta.get("engine")
        tau = meta.get("tau")
        ops_map = meta.get("ops") or {}
        five_ops_on = all(
            ops_map.get(name) == "ours"
            for name in ("add_rmsnorm", "rope_kv_write", "block_attention", "silu_mul", "select_commit")
        )
        if model == "ar" and engine == "reference":
            series = "ar_ref"
        elif model == "ar" and engine == "ours" and five_ops_on and meta.get("packed_qkv"):
            series = "ar_ours"
        elif model == "dllm" and engine == "reference":
            series = "dllm_ref"
        elif (
            model == "dllm"
            and engine == "ours"
            and five_ops_on
            and meta.get("packed_qkv")
            and meta.get("p2")
            and meta.get("early_stop") is not False
        ):
            series = "dllm_g4"
        elif (
            model == "dllm"
            and engine == "ours"
            and five_ops_on
            and meta.get("packed_qkv")
            and not meta.get("p2")
            and meta.get("early_stop") is not False
        ):
            series = "dllm_g2_nop2"
        else:
            continue

        run = load_run(meta_path, hand_grades)
        rows = list(run.rows.values())
        tot_tok = sum(int(r["gen_tokens"]) for r in rows)
        tot_ms = sum(float(r["ms_total"]) for r in rows)
        tps = tot_tok * 1000.0 / tot_ms
        lo, hi = wilson_interval(run.correct, len(rows))
        selected[(series, tau)] = {
            "series": series,
            "tau": tau,
            "correct": run.correct,
            "n": len(rows),
            "acc": run.accuracy * 100.0,
            "ci_low": (run.accuracy - lo) * 100.0,
            "ci_high": (hi - run.accuracy) * 100.0,
            "tok_per_s": tps,
            "tok_per_pass": run.tokens_per_pass,
            "gpu": meta.get("gpu", ""),
        }
    return list(selected.values())


def build_speed_accuracy_plot(
    dirs: list[Path],
    llamacpp_dir: Path | None = Path("results/llamacpp_4060"),
    out_path: Path = Path("docs/report/speed-vs-accuracy-4060.png"),
) -> Path:
    """Render GSM8K-100 Accuracy vs End-to-End tok/s Pareto chart."""
    pts = _collect_points(dirs)
    if not pts:
        raise RuntimeError(f"No matching GSM8K-100 runs found in {[str(d) for d in dirs]}")

    llama_meta = None
    if llamacpp_dir is not None and (llamacpp_dir / "llama_cli_prompts.meta.json").exists():
        llama_meta = json.loads((llamacpp_dir / "llama_cli_prompts.meta.json").read_text())

    fig, ax = plt.subplots(figsize=(10.4, 6.2))
    fig.patch.set_facecolor("white")

    def plot_curve(series_name: str, label: str, color: str, marker: str, ls: str) -> list[dict]:
        sub = sorted(
            [p for p in pts if p["series"] == series_name],
            key=lambda p: (-(p["tau"] or 0.0)),
        )
        if not sub:
            return []
        xs = [p["tok_per_s"] for p in sub]
        ys = [p["acc"] for p in sub]
        yerr_l = [p["ci_low"] for p in sub]
        yerr_h = [p["ci_high"] for p in sub]
        ax.errorbar(
            xs,
            ys,
            yerr=[yerr_l, yerr_h],
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=8,
            capsize=3.5,
            elinewidth=1.0,
            label=label,
            zorder=4,
        )
        return sub

    ref_pts = plot_curve("dllm_ref", "dLLM HF Reference", "#4b5563", "o", "--")
    g4_pts = plot_curve(
        "dllm_g4",
        "dLLM Ours (CUDA Graphs + 5 Ops + Packed QKV + P2)",
        "#0f766e",
        "s",
        "-",
    )

    # Place HF Reference annotations cleanly in open space below points, and Ours above.
    ref_xy = {1.0: (56.0, 44.0), 0.9: (106.0, 44.0), 0.8: (132.0, 39.0), 0.7: (162.0, 44.0)}
    our_xy = {1.0: (98.0, 74.5), 0.9: (146.0, 75.5), 0.8: (182.0, 74.5), 0.7: (202.0, 68.5)}
    for p in ref_pts:
        tx, ty = ref_xy.get(p["tau"], (p["tok_per_s"], p["acc"] - 12.0))
        ax.annotate(
            f"Ref tau={p['tau']}\n{p['correct']}/100 ({p['tok_per_s']:.1f} t/s)",
            xy=(p["tok_per_s"], p["acc"]),
            xytext=(tx, ty),
            textcoords="data",
            ha="center",
            va="center",
            fontsize=7.8,
            color="#374151",
            arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.8, shrinkA=2, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
        )
    for p in g4_pts:
        tx, ty = our_xy.get(p["tau"], (p["tok_per_s"], p["acc"] + 12.0))
        ax.annotate(
            f"Ours tau={p['tau']}\n{p['correct']}/100 ({p['tok_per_s']:.1f} t/s)",
            xy=(p["tok_per_s"], p["acc"]),
            xytext=(tx, ty),
            textcoords="data",
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="#0f766e",
            arrowprops=dict(arrowstyle="-", color="#0f766e", lw=0.8, alpha=0.75, shrinkA=2, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
        )

    for p in pts:
        if p["series"] == "dllm_g2_nop2" and p["tau"] == 0.9:
            ax.scatter(
                [p["tok_per_s"]],
                [p["acc"]],
                marker="D",
                s=58,
                color="#2563eb",
                zorder=5,
                label="dLLM G2 (5-Op + Packed, no P2)",
            )
            ax.annotate(
                f"G2 tau=0.9 (no P2)\n{p['correct']}/100 ({p['tok_per_s']:.1f} t/s)",
                xy=(p["tok_per_s"], p["acc"]),
                xytext=(116.0, 32.5),
                textcoords="data",
                ha="center",
                va="center",
                fontsize=7.6,
                color="#1d4ed8",
                arrowprops=dict(arrowstyle="-", color="#2563eb", lw=0.8, alpha=0.75, shrinkA=2, shrinkB=4),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
            )
        elif p["series"] == "ar_ref":
            ax.errorbar(
                [p["tok_per_s"]],
                [p["acc"]],
                yerr=[[p["ci_low"]], [p["ci_high"]]],
                fmt="^",
                color="#dc2626",
                markersize=9,
                capsize=3.5,
                zorder=6,
                label="AR HF Reference (Qwen2.5-1.5B-Instruct)",
            )
            ax.annotate(
                f"AR HF Ref\n{p['correct']}/100 ({p['tok_per_s']:.1f} t/s)",
                (p["tok_per_s"], p["acc"]),
                xytext=(-18, 16),
                textcoords="offset points",
                ha="right",
                fontsize=8.0,
                color="#b91c1c",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
            )
        elif p["series"] == "ar_ours":
            ax.errorbar(
                [p["tok_per_s"]],
                [p["acc"]],
                yerr=[[p["ci_low"]], [p["ci_high"]]],
                fmt="P",
                color="#991b1b",
                markersize=9,
                capsize=3.5,
                zorder=6,
                label="AR Ours (CUDA Graphs + All Ops + Packed QKV)",
            )
            ax.annotate(
                f"AR Ours\n{p['correct']}/100 ({p['tok_per_s']:.1f} t/s)",
                (p["tok_per_s"], p["acc"]),
                xytext=(12, 10),
                textcoords="offset points",
                ha="left",
                fontsize=8.2,
                fontweight="bold",
                color="#7f1d1d",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
            )

    if llama_meta and "gsm8k" in llama_meta.get("suite_totals", {}):
        st = llama_meta["suite_totals"]["gsm8k"]
        e2e = float(st["e2e_tok_per_s"])
        dec = float(st["decode_tok_per_s"])
        ax.axvline(e2e, color="#b45309", linestyle="-.", linewidth=1.2, alpha=0.75)
        ax.axvline(dec, color="#d97706", linestyle=":", linewidth=1.2, alpha=0.75)
        ax.text(
            e2e + 1.5,
            27.5,
            f"llama.cpp BF16: {e2e:.1f} e2e / {dec:.1f} dec\n(same Qwen2.5 AR model)",
            color="#92400e",
            fontsize=7.6,
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
        )

    all_x = [p["tok_per_s"] for p in pts]
    if llama_meta and "gsm8k" in llama_meta.get("suite_totals", {}):
        all_x.append(float(llama_meta["suite_totals"]["gsm8k"]["decode_tok_per_s"]))
    ax.set_xlim(min(min(all_x) * 0.72, 42), max(max(all_x) * 1.15, 226))
    ax.set_ylim(25, 86)
    ax.set_xlabel("End-to-end throughput on GSM8K-100 (tok/s, higher is faster)", fontsize=10, fontweight="bold")
    ax.set_ylabel("GSM8K-100 Accuracy (%, 95% Wilson CI)", fontsize=10, fontweight="bold")
    ax.set_title(
        "Speed vs. Accuracy Pareto Frontier (RTX 4060 Laptop, BF16, max 512 new tokens)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dirs",
        type=Path,
        nargs="+",
        default=[Path("results/g2_gsm8k_4060"), Path("results/g3_gsm8k_4060"), Path("results/g4_gsm8k_4060")],
    )
    p.add_argument("--llamacpp-dir", type=Path, default=Path("results/llamacpp_4060"))
    p.add_argument("--out", type=Path, default=Path("docs/report/speed-vs-accuracy-4060.png"))
    a = p.parse_args()
    out = build_speed_accuracy_plot(a.dirs, a.llamacpp_dir, a.out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
