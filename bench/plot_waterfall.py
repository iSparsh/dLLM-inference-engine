"""Plot the eight-bar G2 ablation waterfall from `results/waterfall`.

  uv run python bench/plot_waterfall.py
  uv run python bench/plot_waterfall.py results/waterfall --out docs/report/waterfall.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.run_waterfall import (  # noqa: E402
    BarSummary,
    print_waterfall_table,
    summarize_waterfall,
)

FLOOR_MS = 13.57
TEXT_COLOR, MUTED_COLOR, GRID_COLOR = "#191919", "#9c9c9c", "#e3e3e3"
FLOOR_COLOR = "#d1495b"
BAR_COLORS = [
    "#9c9c9c",
    "#5b8ff9",
    "#3aa6a0",
    "#2f9e73",
    "#2a8f5c",
    "#257de0",
    "#f47230",
    "#7b61c9",
]


def short_gpu_name(gpu: str) -> str:
    return gpu.removeprefix("NVIDIA ").removesuffix(" Generation")


def plot_waterfall(
    results_dir: Path = Path("results/waterfall"),
    out: Path = Path("docs/report/waterfall.png"),
    floor_ms: float = FLOOR_MS,
) -> Path:
    """Draw median ms/pass per waterfall bar with min–max error bars."""
    summaries: list[BarSummary] = summarize_waterfall(Path(results_dir))
    print_waterfall_table(summaries)

    positions = list(range(len(summaries)))
    medians = [bar.median_ms_per_pass for bar in summaries]
    lower = [max(0.0, bar.median_ms_per_pass - bar.min_ms_per_pass) for bar in summaries]
    upper = [bar.max_ms_per_pass - bar.median_ms_per_pass for bar in summaries]

    figure, axes = plt.subplots(figsize=(9.5, 5.2))
    axes.bar(
        positions,
        medians,
        width=0.68,
        color=[BAR_COLORS[i % len(BAR_COLORS)] for i in positions],
        edgecolor="white",
        linewidth=1.2,
        yerr=[lower, upper],
        capsize=4,
        error_kw={"ecolor": MUTED_COLOR, "elinewidth": 1.1, "capthick": 1.1},
        zorder=3,
    )
    axes.axhline(
        floor_ms,
        linestyle="--",
        linewidth=1.3,
        color=FLOOR_COLOR,
        label=f"{floor_ms:.2f} ms cuBLAS floor (M=32)",
        zorder=4,
    )
    for index, bar in enumerate(summaries):
        delta = ""
        if index:
            change = bar.median_ms_per_pass - summaries[index - 1].median_ms_per_pass
            delta = f"\n{change:+.2f} ms"
        axes.annotate(
            f"{bar.median_ms_per_pass:.2f} ms\n{bar.median_tok_per_s:.1f} tok/s{delta}",
            (index, bar.max_ms_per_pass),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT_COLOR,
        )

    axes.set_xticks(positions)
    axes.set_xticklabels(
        [bar.label for bar in summaries], rotation=22, ha="right", fontsize=9
    )
    axes.set_ylabel("Time per forward pass (ms)")
    gpu = short_gpu_name(summaries[0].gpu)
    axes.set_title(
        f"G2 ablation waterfall — {gpu}\nmedian of {summaries[0].n} repeats, GSM8K, τ = 0.9",
        loc="left",
        fontsize=11,
        color=TEXT_COLOR,
    )
    axes.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, loc="upper right")
    axes.margins(y=0.16)
    figure.tight_layout()

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=200)
    plt.close(figure)
    print(f"{out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "results_dir",
        type=Path,
        nargs="?",
        default=Path("results/waterfall"),
        help="folder of run metadata and JSONL rows",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/report/waterfall.png"),
        help="PNG output path",
    )
    parser.add_argument(
        "--floor-ms",
        type=float,
        default=FLOOR_MS,
        help="cuBLAS floor line in ms (default: 13.57, M=32)",
    )
    args = parser.parse_args()
    plot_waterfall(args.results_dir, args.out, args.floor_ms)


if __name__ == "__main__":
    main()
