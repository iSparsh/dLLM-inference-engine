"""Plot step-cost ms/pass vs M, cuBLAS GEMM floor, and break-even tok/pass (R3)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from bench.run_step_cost import M_VALUES, summarize_step_cost

TEXT_COLOR, MUTED_COLOR, GRID_COLOR = "#191919", "#6b7280", "#e5e7eb"
L128_COLOR, L512_COLOR, FLOOR_COLOR = "#2563eb", "#7c3aed", "#374151"
GSM8K_COLOR, PROSE_COLOR = "#0f766e", "#d97706"


def load_step_cost(folder: Path) -> tuple[dict[int, list[dict]], dict]:
    """Load the latest step-cost JSONL + meta sidecar from folder."""
    metas = sorted(Path(folder).glob("*.meta.json"), key=lambda p: p.name)
    if not metas:
        raise ValueError(f"No step-cost runs found in {folder}")
    meta_path = metas[-1]
    jsonl_path = meta_path.with_name(meta_path.name.removesuffix(".meta.json") + ".jsonl")
    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    meta = json.loads(meta_path.read_text())
    return summarize_step_cost(rows), meta


def plot_step_cost(
    results_dir: Path = Path("results/step_cost_4060"),
    out_path: Path = Path("docs/report/step-cost-4060.png"),
) -> Path:
    """Render two-panel step-cost curve and break-even tok/pass comparison."""
    by_L, meta = load_step_cost(results_dir)
    gpu = str(meta.get("gpu") or "RTX 4060 Laptop").removeprefix("NVIDIA ")

    fig, (ax_ms, ax_be) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    fig.patch.set_facecolor("white")

    styles = {
        128: (L128_COLOR, "o", "L = 128 prefix"),
        512: (L512_COLOR, "s", "L = 512 prefix"),
    }

    # Left: ms/pass vs M + cuBLAS GEMM floor
    first_group = next(iter(by_L.values()))
    ms_all = [r["M"] for r in first_group]
    floors = [r["cublas_floor_ms"] for r in first_group]
    ax_ms.plot(
        ms_all,
        floors,
        color=FLOOR_COLOR,
        linestyle="--",
        linewidth=1.8,
        marker="d",
        markersize=4.5,
        label="cuBLAS linear floor (28L + head)",
        zorder=2,
    )

    for L, group in by_L.items():
        color, marker, label = styles.get(L, ("#1f2937", "^", f"L = {L} prefix"))
        xs = [r["M"] for r in group]
        ys = [r["ms_median"] for r in group]
        ax_ms.plot(xs, ys, color=color, linewidth=2.0, label=label, zorder=3)
        for r in group:
            is_k2 = r["attention_backend"] == "ours"
            ax_ms.scatter(
                [r["M"]],
                [r["ms_median"]],
                color=color if is_k2 else "white",
                edgecolor=color,
                linewidth=1.6,
                marker=marker,
                s=48 if is_k2 else 44,
                zorder=4,
            )

    ms_offsets = {
        1: ((0, 9), "center"),
        32: ((0, -14), "center"),
        64: ((0, -14), "center"),
        128: ((8, -10), "left"),
        256: ((8, -8), "left"),
    }
    for r in by_L[128]:
        if r["M"] in ms_offsets:
            xy, ha = ms_offsets[r["M"]]
            ax_ms.annotate(
                f"{r['ms_median']:.1f}",
                (r["M"], r["ms_median"]),
                xytext=xy,
                textcoords="offset points",
                ha=ha,
                fontsize=7.6,
                color=L128_COLOR,
            )
    for r in by_L.get(512, []):
        if r["M"] in (64, 128, 256):
            ax_ms.annotate(
                f"{r['ms_median']:.1f}",
                (r["M"], r["ms_median"]),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=7.6,
                color=L512_COLOR,
            )

    backend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=L128_COLOR, markeredgecolor=L128_COLOR, markersize=6.5, label="Filled: K2 CUDA attn (M=1, 32k)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=L128_COLOR, markeredgewidth=1.6, markersize=6.5, label="Hollow: Stock SDPA (other M)"),
    ]
    h_ms, _ = ax_ms.get_legend_handles_labels()
    ax_ms.legend(handles=h_ms + backend_handles, loc="upper left", fontsize=7.8, frameon=True)
    ax_ms.set_title(f"Step Cost per Graph Replay vs. Query Rows M — {gpu}", loc="left", fontsize=10.2, fontweight="bold")
    ax_ms.set_xlabel("Query rows M per forward pass (log₂ scale)", fontsize=9.5, fontweight="bold")
    ax_ms.set_ylabel("Median latency (ms/pass)", fontsize=9.5, fontweight="bold")

    # Right: Break-even tokens/pass = ms(M) / ms(1)
    for L, group in by_L.items():
        color, marker, label = styles.get(L, ("#1f2937", "^", f"L = {L} prefix"))
        xs = [r["M"] for r in group]
        bes = [r["break_even_tok_per_pass"] for r in group]
        ax_be.plot(xs, bes, color=color, linewidth=2.0, label=f"Break-even ratio ({label})", zorder=3)
        for r in group:
            is_k2 = r["attention_backend"] == "ours"
            ax_be.scatter(
                [r["M"]],
                [r["break_even_tok_per_pass"]],
                color=color if is_k2 else "white",
                edgecolor=color,
                linewidth=1.6,
                marker=marker,
                s=46 if is_k2 else 42,
                zorder=4,
            )

    ax_be.axhline(2.16, color=GSM8K_COLOR, linestyle="-.", linewidth=1.6, label="GSM8K τ=0.9 realized (2.16 tok/pass)", zorder=2)
    ax_be.axhline(1.19, color=PROSE_COLOR, linestyle=":", linewidth=1.8, label="Prose τ=0.9 realized (1.19 tok/pass)", zorder=2)
    ax_be.axhline(1.00, color=MUTED_COLOR, linestyle="--", linewidth=1.0, alpha=0.7, zorder=1)

    be_offsets = {
        32: ((0, -14), "center"),
        64: ((0, -14), "center"),
        128: ((8, -9), "left"),
        256: ((8, -6), "left"),
    }
    for r in by_L[128]:
        if r["M"] in be_offsets:
            xy, ha = be_offsets[r["M"]]
            ax_be.annotate(
                f"{r['break_even_tok_per_pass']:.2f}",
                (r["M"], r["break_even_tok_per_pass"]),
                xytext=xy,
                textcoords="offset points",
                ha=ha,
                fontsize=7.6,
                color=L128_COLOR,
            )
    for r in by_L.get(512, []):
        if r["M"] in (64, 128, 256):
            ax_be.annotate(
                f"{r['break_even_tok_per_pass']:.2f}",
                (r["M"], r["break_even_tok_per_pass"]),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=7.6,
                color=L512_COLOR,
            )

    ax_be.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax_be.set_title("Break-Even Tokens/Pass vs. Realized Acceptance (τ = 0.9)", loc="left", fontsize=10.2, fontweight="bold")
    ax_be.set_xlabel("Query rows M per forward pass (log₂ scale)", fontsize=9.5, fontweight="bold")
    ax_be.set_ylabel("Break-even tokens/pass = ms(M) / ms(1)", fontsize=9.5, fontweight="bold")

    for ax in (ax_ms, ax_be):
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.75, 420)
        ax.set_xticks(list(M_VALUES))
        ax.set_xticklabels([str(m) for m in M_VALUES], fontsize=7.8)
        ax.grid(True, linestyle="--", alpha=0.35, color=GRID_COLOR)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax_be.set_ylim(0.85, max(max(r["break_even_tok_per_pass"] for g in by_L.values() for r in g) * 1.15, 2.55))
    ax_ms.set_ylim(0, max(r["ms_median"] for g in by_L.values() for r in g) * 1.18)

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/step_cost_4060"))
    parser.add_argument("--out", type=Path, default=Path("docs/report/step-cost-4060.png"))
    args = parser.parse_args()
    plot_step_cost(args.results_dir, args.out)


if __name__ == "__main__":
    main()
