"""Plot the attention length sweep written by `bench/bench_op.py --sweep-L`.

  uv run python bench/plot_attention_sweep.py
  uv run python bench/plot_attention_sweep.py results/attention_4060 --out docs/report/attention-sweep-4060.png
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEXT_COLOR, MUTED_COLOR, GRID_COLOR = "#191919", "#9c9c9c", "#e3e3e3"
LENGTHS = [128, 256, 512, 1024, 2048, 4096]
M_VALUES = [1, 32, 64]
IMPLEMENTATION_ORDER = [
    "ours+graph",
    "hf_cat+graph",
    "sdpa_nomask+graph",
    "torch_full_capacity_reference+graph",
]
STYLES = {
    "ours+graph": {"color": "#257de0", "marker": "o", "label": "ours+graph (K2 v3)"},
    "hf_cat+graph": {"color": "#f47230", "marker": "s", "label": "hf_cat+graph"},
    "sdpa_nomask+graph": {
        "color": "#00b894",
        "marker": "^",
        "label": "sdpa_nomask+graph",
    },
    "torch_full_capacity_reference+graph": {
        "color": "#9c9c9c",
        "marker": "D",
        "label": "torch full capacity + graph",
    },
}
FALLBACK = [
    {"color": "#7b61c9", "marker": "v"},
    {"color": "#d1495b", "marker": "P"},
    {"color": "#8c6d31", "marker": "X"},
]


def short_gpu_name(gpu: str) -> str:
    return gpu.removeprefix("NVIDIA ").removesuffix(" Generation")


def rows_path_for(meta_path: Path) -> Path:
    """`<run_id>.meta.json` pairs with `<run_id>.jsonl`."""
    return meta_path.with_name(meta_path.name.removesuffix(".meta.json") + ".jsonl")


def load_attention_points(folder: Path) -> tuple[dict[tuple[int, str], list[tuple[int, float]]], str]:
    """Return `(M, implementation) -> sorted [(L, median ms)]` plus the GPU name."""
    folder = Path(folder)
    collected: dict[tuple[int, str], dict[int, list[float]]] = {}
    gpu = "unknown"
    for meta_path in sorted(folder.glob("*.meta.json")):
        meta = json.loads(meta_path.read_text())
        gpu = meta.get("gpu") or gpu
        path = rows_path_for(meta_path)
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("op") != "block_attention":
                continue
            key = (int(row["M"]), row["implementation"])
            collected.setdefault(key, {}).setdefault(int(row["L"]), []).append(
                float(row["ms"])
            )
    points = {
        key: sorted((length, statistics.median(samples)) for length, samples in by_len.items())
        for key, by_len in collected.items()
    }
    return points, gpu


def ordered_implementations(implementations: set[str]) -> list[str]:
    known = [name for name in IMPLEMENTATION_ORDER if name in implementations]
    return known + sorted(implementations - set(known))


def print_attention_table(points: dict[tuple[int, str], list[tuple[int, float]]]) -> None:
    """Markdown table of ms per L for every observed M and implementation."""
    observed_lengths = sorted({length for series in points.values() for length, _ in series})
    header = "| M | Implementation | " + " | ".join(str(length) for length in observed_lengths) + " |"
    print(header)
    print("|---" * (len(observed_lengths) + 2) + "|")
    for m in M_VALUES:
        implementations = ordered_implementations(
            {implementation for (row_m, implementation) in points if row_m == m}
        )
        for implementation in implementations:
            series = dict(points[(m, implementation)])
            cells = [
                f"{series[length]:.4f}" if length in series else "—"
                for length in observed_lengths
            ]
            print(f"| {m} | {implementation} | " + " | ".join(cells) + " |")


def plot_attention_sweep(
    results_dir: Path = Path("results/attention_4060"),
    out: Path = Path("docs/report/attention-sweep-4060.png"),
) -> Path:
    """Draw one ms-vs-L panel per M with a log-2 length axis."""
    points, gpu = load_attention_points(Path(results_dir))
    if not points:
        raise ValueError(f"No block_attention rows in {results_dir}.")
    print_attention_table(points)

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharex=True)
    plotted: dict[str, object] = {}
    for axis, m in zip(axes, M_VALUES):
        implementations = ordered_implementations(
            {implementation for (row_m, implementation) in points if row_m == m}
        )
        for index, implementation in enumerate(implementations):
            series = points.get((m, implementation), [])
            if not series:
                continue
            style = STYLES.get(implementation) or FALLBACK[index % len(FALLBACK)]
            (line,) = axis.plot(
                [length for length, _ in series],
                [ms for _, ms in series],
                linewidth=1.8,
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=0.8,
                zorder=3,
                **style,
            )
            plotted.setdefault(implementation, line)
        axis.set_title(f"M = {m}", loc="left", fontsize=11, color=TEXT_COLOR)
        axis.set_xscale("log", base=2)
        axis.set_xticks(LENGTHS)
        axis.set_xticklabels([str(length) for length in LENGTHS], fontsize=8)
        axis.minorticks_off()
        axis.set_xlabel("Valid KV length L")
        axis.grid(color=GRID_COLOR, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Time per attention call (ms)")

    labels = [
        (STYLES[implementation]["label"] if implementation in STYLES else implementation)
        for implementation in plotted
    ]
    figure.legend(
        list(plotted.values()),
        labels,
        loc="upper center",
        ncol=max(1, len(plotted)),
        frameon=False,
        fontsize=9,
    )
    figure.suptitle(
        f"K2 v3 block attention vs L — {short_gpu_name(gpu)}, CUDA Graph replay, batch 1",
        x=0.01,
        ha="left",
        fontsize=12,
        color=TEXT_COLOR,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))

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
        default=Path("results/attention_4060"),
        help="folder written by bench/bench_op.py --sweep-L",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/report/attention-sweep-4060.png"),
        help="PNG output path",
    )
    args = parser.parse_args()
    plot_attention_sweep(args.results_dir, args.out)


if __name__ == "__main__":
    main()
