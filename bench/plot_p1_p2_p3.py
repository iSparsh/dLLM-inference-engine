"""Summarize G3 P1/P2/P3 measurements and render `docs/report/p1-p2-p3.png`.

  uv run python bench/plot_p1_p2_p3.py
  uv run python bench/plot_p1_p2_p3.py --out docs/report/p1-p2-p3.png
"""

import argparse
import collections
from dataclasses import dataclass
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT_COLOR, MUTED_COLOR, GRID_COLOR = "#191919", "#7a7a7a", "#e3e3e3"
PASS_COLOR, T09_COLOR, T07_COLOR, BREAK_COLOR = "#257de0", "#7b61c9", "#3aa6a0", "#d1495b"

TAG_ORDER = [
    ("g3_tau09_finish_block", "τ=0.9\nFinish block", "#9c9c9c"),
    ("g3_tau09_p1", "τ=0.9\nP1", "#257de0"),
    ("g3_tau09_p1_p2", "τ=0.9\nP1+P2", "#7b61c9"),
    ("g3_tau07_p1", "τ=0.7\nP1", "#3aa6a0"),
    ("g3_tau07_p1_p2", "τ=0.7\nP1+P2", "#2a8f5c"),
]


@dataclass
class P1P2Summary:
    tag: str
    label: str
    color: str
    n: int
    median_ms_total: float
    min_ms_total: float
    max_ms_total: float
    median_tok_per_s: float
    min_tok_per_s: float
    max_tok_per_s: float
    median_ms_per_pass: float
    passes: int
    tokens: int
    captures: int | None
    p2_attempts: int
    p2_hits: int
    gpu: str


@dataclass
class ProfilePoint:
    L: int
    ms_m32: float
    ms_m64: float
    attn_m32: float
    attn_m64: float
    c_overhead: float


def load_p1_p2_summaries(results_dir: Path) -> list[P1P2Summary]:
    """Load 3-repeat medians per tag from `results/g3_p1_p2`."""
    by_tag: dict[str, list[dict]] = collections.defaultdict(list)
    for meta_path in sorted(Path(results_dir).glob("*.meta.json")):
        meta = json.loads(meta_path.read_text())
        tag = meta.get("tag")
        if not tag:
            continue
        jsonl = meta_path.with_suffix("").with_suffix(".jsonl")
        rows = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
        if not rows:
            continue
        ms_total = sum(r["ms_total"] for r in rows)
        passes = sum(r["passes"] for r in rows)
        tokens = sum(r["gen_tokens"] for r in rows)
        by_tag[tag].append(
            {
                "ms_total": ms_total,
                "passes": passes,
                "tokens": tokens,
                "ms_per_pass": ms_total / passes,
                "tok_per_s": tokens * 1000.0 / ms_total,
                "captures": meta.get("captures"),
                "p2_attempts": sum(r.get("p2_attempts", 0) for r in rows),
                "p2_hits": sum(r.get("p2_hits", 0) for r in rows),
                "gpu": meta.get("gpu", "GPU"),
            }
        )

    out: list[P1P2Summary] = []
    for tag, label, color in TAG_ORDER:
        runs = sorted(by_tag.get(tag, []), key=lambda r: r["tok_per_s"])
        if not runs:
            continue
        captures = runs[-1]["captures"]
        out.append(
            P1P2Summary(
                tag=tag,
                label=label,
                color=color,
                n=len(runs),
                median_ms_total=statistics.median(r["ms_total"] for r in runs),
                min_ms_total=min(r["ms_total"] for r in runs),
                max_ms_total=max(r["ms_total"] for r in runs),
                median_tok_per_s=statistics.median(r["tok_per_s"] for r in runs),
                min_tok_per_s=min(r["tok_per_s"] for r in runs),
                max_tok_per_s=max(r["tok_per_s"] for r in runs),
                median_ms_per_pass=statistics.median(r["ms_per_pass"] for r in runs),
                passes=int(round(statistics.median(r["passes"] for r in runs))),
                tokens=int(round(statistics.median(r["tokens"] for r in runs))),
                captures=captures,
                p2_attempts=int(round(statistics.median(r["p2_attempts"] for r in runs))),
                p2_hits=int(round(statistics.median(r["p2_hits"] for r in runs))),
                gpu=runs[0]["gpu"],
            )
        )
    if not out:
        raise ValueError(f"No tagged G3 P1/P2 runs found in {results_dir}")
    return out


def load_profile_pairs(profile_dir: Path) -> list[ProfilePoint]:
    """Load matched M=32 and M=64 profiler runs by context length L."""
    by_L: dict[int, dict[bool, tuple[float, float]]] = collections.defaultdict(dict)
    for meta_path in sorted(Path(profile_dir).glob("*.meta.json")):
        meta = json.loads(meta_path.read_text())
        jsonl = meta_path.with_suffix("").with_suffix(".jsonl")
        row = json.loads(jsonl.read_text().splitlines()[0])
        by_L[int(meta["L"])][bool(meta.get("p2", False))] = (
            float(row["ms_median"]),
            float(row["by_category_ms"]["attention"]),
        )
    points: list[ProfilePoint] = []
    for L in sorted(by_L):
        pair = by_L[L]
        if False not in pair or True not in pair:
            continue
        ms32, attn32 = pair[False]
        ms64, attn64 = pair[True]
        points.append(
            ProfilePoint(
                L=L,
                ms_m32=ms32,
                ms_m64=ms64,
                attn_m32=attn32,
                attn_m64=attn64,
                c_overhead=ms64 / ms32 - 1.0,
            )
        )
    if not points:
        raise ValueError(f"No paired M=32/M=64 profiler entries found in {profile_dir}")
    return points


def load_hit_rates(hit_rates_dir: Path) -> dict[float, tuple[float, float]]:
    """Return {tau: (best_p3_hit_rate, p3_applicable_fraction)}."""
    files = sorted(Path(hit_rates_dir).glob("*.jsonl"), key=lambda p: p.name)
    if not files:
        raise ValueError(f"No hit-rate JSONL files found in {hit_rates_dir}")
    rates: dict[float, tuple[float, float]] = {}
    for line in files[-1].read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tau = float(row["tau"])
        best_h = max(rule["hit_rate"] for rule in row["p3_rules"].values())
        rates[tau] = (best_h, float(row["p3_applicable_fraction"]))
    return rates


def plot_p1_p2_p3(
    p1_p2_dir: Path = Path("results/g3_p1_p2"),
    profile_dir: Path = Path("results/profile_p2"),
    hit_rates_dir: Path = Path("results/hit_rates"),
    out: Path = Path("docs/report/p1-p2-p3.png"),
) -> Path:
    """Plot P1/P2 realized throughput & pass savings (left) and P3 net speedup vs c(L) (right)."""
    bars = load_p1_p2_summaries(Path(p1_p2_dir))
    points = load_profile_pairs(Path(profile_dir))
    rates = load_hit_rates(Path(hit_rates_dir))

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.0, 5.0))

    # Left: P1 and P2 end-to-end throughput & passes across 10 GSM8K prompts.
    xs = list(range(len(bars)))
    vals = [b.median_tok_per_s for b in bars]
    yerr_lo = [max(0.0, b.median_tok_per_s - b.min_tok_per_s) for b in bars]
    yerr_hi = [max(0.0, b.max_tok_per_s - b.median_tok_per_s) for b in bars]
    ax_left.bar(
        xs,
        vals,
        width=0.62,
        color=[b.color for b in bars],
        edgecolor="white",
        linewidth=1.2,
        yerr=[yerr_lo, yerr_hi],
        capsize=4,
        error_kw={"ecolor": MUTED_COLOR, "elinewidth": 1.1},
        zorder=3,
    )
    for i, b in enumerate(bars):
        p2_note = f"\n{b.p2_hits}/{b.p2_attempts} hits" if b.p2_attempts else ""
        ax_left.annotate(
            f"{b.median_tok_per_s:.1f} tok/s\n{b.passes} passes{p2_note}",
            (i, b.max_tok_per_s),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT_COLOR,
        )
    ax_left.set_xticks(xs)
    ax_left.set_xticklabels([b.label for b in bars], fontsize=9)
    ax_left.set_ylabel("Throughput (tok/s)")
    gpu = bars[0].gpu.removeprefix("NVIDIA ").removesuffix(" Generation")
    ax_left.set_title(
        f"P1 & P2 end-to-end throughput — {gpu}\n10 GSM8K prompts, all 5 ops + packed QKV (N={bars[0].n})",
        loc="left",
        fontsize=10.5,
        color=TEXT_COLOR,
    )
    ax_left.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax_left.set_axisbelow(True)
    ax_left.spines[["top", "right"]].set_visible(False)
    ax_left.margins(y=0.22)

    # Right: P3 projected net speedup (1 + h*f) / (1 + f*c(L)) using measured M=64 c(L).
    Ls = [p.L for p in points]
    tau_styles = {
        0.9: (T09_COLOR, "o", (0, 7), "bottom"),
        0.7: (T07_COLOR, "s", (0, -8), "top"),
    }
    pill = {"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}
    for idx, tau in enumerate(sorted(rates, reverse=True)):
        h, f = rates[tau]
        color, marker, offset, va = tau_styles.get(tau, (PASS_COLOR, "^", (0, 7), "bottom"))
        series = [(1.0 + h * f) / (1.0 + f * p.c_overhead) for p in points]
        ax_right.plot(
            Ls,
            series,
            marker=marker,
            linewidth=2.0,
            color=color,
            label=f"τ = {tau:g} upper bound (h={h:.1%}, f={f:.1%})",
            zorder=4,
        )
        for p, val in zip(points, series):
            txt = f"{val:.2f}×\n(+{p.c_overhead:.1%})" if idx == 0 else f"{val:.2f}×"
            ax_right.annotate(
                txt,
                (p.L, val),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=7.6,
                color=color,
                bbox=pill,
            )
    ax_right.axhline(
        1.0, linestyle="--", linewidth=1.2, color=BREAK_COLOR, label="1.00× break-even", zorder=2
    )
    if 0.9 in rates:
        h09, f09 = rates[0.9]
        ax_right.axhline(
            (1.0 + h09 * f09) / (1.0 + f09 * 0.022),
            linestyle=":",
            linewidth=1.1,
            color=T09_COLOR,
            alpha=0.65,
            label=f"Pilot GEMM-only bound (c=2.2%: {(1 + h09*f09)/(1 + f09*0.022):.2f}×)",
            zorder=2,
        )
    ax_right.axvline(
        512, linestyle="-.", linewidth=1.0, color=MUTED_COLOR, alpha=0.7, zorder=1
    )
    ax_right.annotate(
        "K2 M=64 crossover\n(L ≥ 512)",
        (512, 1.015),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=7.8,
        color=MUTED_COLOR,
    )
    ax_right.set_xscale("log", base=2)
    ax_right.set_xticks(Ls)
    ax_right.set_xticklabels([str(L) for L in Ls], fontsize=9)
    ax_right.set_xlabel("Context length L (tokens)")
    ax_right.set_ylabel("P3 projected speedup (1 + h·f) / (1 + f·c(L))")
    ax_right.set_title(
        "P3 go/no-go: M=64 cost c(L) erodes speedup\n(excludes 2-branch attention & verify overhead)",
        loc="left",
        fontsize=10.5,
        color=TEXT_COLOR,
    )
    ax_right.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax_right.set_axisbelow(True)
    ax_right.spines[["top", "right"]].set_visible(False)
    ax_right.set_ylim(0.90, 1.38)
    ax_right.legend(frameon=False, loc="lower left", fontsize=8)

    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"{out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p1-p2-dir", type=Path, default=Path("results/g3_p1_p2"))
    parser.add_argument("--profile-dir", type=Path, default=Path("results/profile_p2"))
    parser.add_argument("--hit-rates-dir", type=Path, default=Path("results/hit_rates"))
    parser.add_argument("--out", type=Path, default=Path("docs/report/p1-p2-p3.png"))
    args = parser.parse_args()
    plot_p1_p2_p3(args.p1_p2_dir, args.profile_dir, args.hit_rates_dir, args.out)


if __name__ == "__main__":
    main()
