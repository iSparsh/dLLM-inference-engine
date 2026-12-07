"""Plot the G4 RTX 4060 benchmark grid across GSM8K and non-math prose prompts.

Compares HF Reference vs Ours (dLLM: 5-op + Packed QKV + P2 across tau=1.0/0.9/0.7;
AR: 5-op + Packed QKV) plus optional CUDA llama.cpp BF16 reference lines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CATEGORIES = [
    ("dLLM\ntau=1.0", "dllm_ref_tau1.0", "dllm_ours_tau1.0"),
    ("dLLM\ntau=0.9", "dllm_ref_tau0.9", "dllm_ours_tau0.9"),
    ("dLLM\ntau=0.7", "dllm_ref_tau0.7", "dllm_ours_tau0.7"),
    ("AR\n(Qwen2.5)", "ar_ref", "ar_ours"),
]


def _lookup(rows: list[dict], suite: str, short_tag: str) -> dict | None:
    target = f"{suite}__{short_tag}"
    for r in rows:
        if r.get("suite") == suite and r.get("tag") == target:
            return r
    return None


def build_grid_plot(
    grid_dir: Path = Path("results/grid_4060"),
    llamacpp_dir: Path | None = Path("results/llamacpp_4060"),
    out_path: Path = Path("docs/report/grid-4060.png"),
) -> Path:
    """Render two-panel grouped bar chart (GSM8K vs Prose) to docs/report/grid-4060.png."""
    summary_path = grid_dir / "summary.json"
    rows = json.loads(summary_path.read_text())

    llama_meta = None
    if llamacpp_dir is not None and (llamacpp_dir / "llama_cli_prompts.meta.json").exists():
        llama_meta = json.loads((llamacpp_dir / "llama_cli_prompts.meta.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), sharey=True, gridspec_kw={"wspace": 0.08})
    fig.patch.set_facecolor("white")

    max_tps = 0.0
    for suite in ("gsm8k", "prose"):
        for _, ref_tag, ours_tag in CATEGORIES:
            for tag in (ref_tag, ours_tag):
                item = _lookup(rows, suite, tag)
                if item:
                    max_tps = max(max_tps, float(item.get("max_tok_per_s", item["median_tok_per_s"])))
    if llama_meta:
        for suite in ("gsm8k", "prose"):
            st = llama_meta.get("suite_totals", {}).get(suite, {})
            max_tps = max(max_tps, float(st.get("decode_tok_per_s", 0.0)), float(st.get("e2e_tok_per_s", 0.0)))
    y_limit = max(max_tps * 1.24, 50.0)

    titles = {
        "gsm8k": "GSM8K Reasoning (10 prompts, max 512 tokens)",
        "prose": "Non-Math Prose (10 prompts, max 512 tokens)",
    }

    width = 0.36
    x = list(range(len(CATEGORIES)))

    for idx, (ax, suite) in enumerate(zip(axes, ("gsm8k", "prose"))):
        ref_vals, ref_tpp, ref_err_l, ref_err_h = [], [], [], []
        our_vals, our_tpp, our_err_l, our_err_h = [], [], [], []
        for _, ref_tag, ours_tag in CATEGORIES:
            r_ref = _lookup(rows, suite, ref_tag)
            r_our = _lookup(rows, suite, ours_tag)
            for src, vals, tpp, el, eh in [
                (r_ref, ref_vals, ref_tpp, ref_err_l, ref_err_h),
                (r_our, our_vals, our_tpp, our_err_l, our_err_h),
            ]:
                if src:
                    m = float(src["median_tok_per_s"])
                    vals.append(m)
                    tpp.append(float(src["tokens_per_pass"]))
                    el.append(max(0.0, m - float(src.get("min_tok_per_s", m))))
                    eh.append(max(0.0, float(src.get("max_tok_per_s", m)) - m))
                else:
                    vals.append(0.0)
                    tpp.append(0.0)
                    el.append(0.0)
                    eh.append(0.0)

        x_ref = [xi - width / 2 for xi in x]
        x_our = [xi + width / 2 for xi in x]

        bars_ref = ax.bar(
            x_ref,
            ref_vals,
            width=width,
            color="#9ca3af",
            edgecolor="#374151",
            linewidth=0.7,
            label="HF Reference",
            zorder=3,
        )
        bars_our = ax.bar(
            x_our,
            our_vals,
            width=width,
            color=["#0f766e", "#0f766e", "#0f766e", "#b91c1c"],
            edgecolor="#111827",
            linewidth=0.7,
            label="Ours (dLLM green / AR red)",
            zorder=3,
        )
        ax.errorbar(
            x_ref,
            ref_vals,
            yerr=[ref_err_l, ref_err_h],
            fmt="none",
            ecolor="#111827",
            elinewidth=1.1,
            capsize=3,
            zorder=4,
        )
        ax.errorbar(
            x_our,
            our_vals,
            yerr=[our_err_l, our_err_h],
            fmt="none",
            ecolor="#111827",
            elinewidth=1.1,
            capsize=3,
            zorder=4,
        )

        for b, val, t in zip(bars_ref, ref_vals, ref_tpp):
            if val > 0:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    val + y_limit * 0.022,
                    f"{val:.1f}\n({t:.2f}/p)",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color="#374151",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
                    zorder=5,
                )
        for b, val, t in zip(bars_our, our_vals, our_tpp):
            if val > 0:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    val + y_limit * 0.022,
                    f"{val:.1f}\n({t:.2f}/p)",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#111827",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
                    zorder=5,
                )

        if llama_meta and suite in llama_meta.get("suite_totals", {}):
            st = llama_meta["suite_totals"][suite]
            e2e = float(st["e2e_tok_per_s"])
            dec = float(st["decode_tok_per_s"])
            ax.axhline(
                e2e,
                color="#7c2d12",
                linestyle="-.",
                linewidth=1.3,
                alpha=0.65,
                zorder=2,
                label=f"llama.cpp BF16 e2e ({e2e:.1f})" if idx == 0 else None,
            )
            ax.axhline(
                dec,
                color="#d97706",
                linestyle=":",
                linewidth=1.3,
                alpha=0.7,
                zorder=2,
                label=f"llama.cpp BF16 decode ({dec:.1f})" if idx == 0 else None,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([c[0] for c in CATEGORIES], fontsize=9.2)
        ax.set_title(titles[suite], fontsize=11, fontweight="bold")
        ax.set_ylim(0, y_limit)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel("End-to-end throughput (tok/s, median of repeats)", fontsize=10, fontweight="bold")

    axes[0].legend(loc="upper left", fontsize=8.3, frameon=True)
    fig.suptitle(
        "dLLM vs AR Throughput Grid (RTX 4060 Laptop, BF16, numbers in parentheses = tok/pass)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid-dir", type=Path, default=Path("results/grid_4060"))
    p.add_argument("--llamacpp-dir", type=Path, default=Path("results/llamacpp_4060"))
    p.add_argument("--out", type=Path, default=Path("docs/report/grid-4060.png"))
    a = p.parse_args()
    out = build_grid_plot(a.grid_dir, a.llamacpp_dir, a.out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
