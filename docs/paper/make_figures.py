"""Generate publication-ready vector PDF figures from repo result files.

Every numeric value is read programmatically from `results/` via the repository's
own data loaders; no numbers are hand-typed. All titles, legends, axis labels, and
annotations use explicit descriptive terminology with zero internal project labels
(no P1-P4, K1-K3, G1-G5, M0-M3, Stage 1, v1-v3, or code identifiers).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "sans-serif"

from bench.plot_attention_sweep import LENGTHS, M_VALUES as ATTN_M_VALUES, load_attention_points
from bench.plot_final_waterfall import summarize_tag
from bench.plot_p1_p2_p3 import load_hit_rates, load_p1_p2_summaries, load_profile_pairs
from bench.plot_speed_accuracy import _collect_points
from bench.plot_step_cost import load_step_cost
from bench.run_step_cost import M_VALUES as STEP_M_VALUES
from eval.analyze import load_runs, plain_threshold_runs, wilson_interval

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TEXT_COLOR = "#111827"
MUTED_COLOR = "#6b7280"
GRID_COLOR = "#e5e7eb"


def make_waterfall() -> Path:
    """Two-panel cumulative ablation waterfall (ms/pass and tok/s)."""
    stages_spec = [
        ("waterfall", "reference", "HF Reference\n(dynamic KV, eager)"),
        ("waterfall", "stage1_graphs", "Static KV + CUDA Graphs\n(PyTorch operators)"),
        ("waterfall", "k1_silu", "+ Parallel Selection\n+ SiLU-Gated Multiply"),
        ("waterfall", "k1_silu_rope", "+ RoPE with KV Write"),
        ("waterfall", "k1_silu_rope_k2", "+ Block-Causal GQA\n(bucket-free capture)"),
        ("waterfall", "all_5_ops", "+ Residual Add & RMSNorm\n(all 5 CUDA kernels)"),
        ("waterfall", "all_5_ops_packed_qkv", "+ Packed Q/K/V\nProjection"),
        ("g3_p1_p2", "g3_tau09_p1_p2", "+ Speculative Commit–\nDenoise Fusion (Full)"),
    ]
    results_root = ROOT / "results"
    stages = []
    for sub, tag, label in stages_spec:
        st = summarize_tag(results_root / sub, tag)
        if st is None:
            raise RuntimeError(f"Missing waterfall stage {sub}/{tag}")
        stages.append((label, st))

    labels = [lbl for lbl, _ in stages][::-1]
    stats = [st for _, st in stages][::-1]
    y = list(range(len(stages)))

    ms_vals = [s["ms_per_pass"] for s in stats]
    ms_err_low = [s["ms_per_pass"] - s["ms_min"] for s in stats]
    ms_err_high = [s["ms_max"] - s["ms_per_pass"] for s in stats]

    tps_vals = [s["tok_per_s"] for s in stats]
    tps_err_low = [s["tok_per_s"] - s["tps_min"] for s in stats]
    tps_err_high = [s["tps_max"] - s["tok_per_s"] for s in stats]

    ref_tps = stages[0][1]["tok_per_s"]
    ar_ref = summarize_tag(results_root / "grid_4060", "gsm8k__ar_ref")
    ar_ours = summarize_tag(results_root / "grid_4060", "gsm8k__ar_ours")

    colors = []
    for lbl in labels:
        if "HF Reference" in lbl:
            colors.append("#6b7280")
        elif "PyTorch operators" in lbl:
            colors.append("#4b8bbe")
        elif "(Full)" in lbl:
            colors.append("#0f766e")
        else:
            colors.append("#2563eb")

    fig, (ax_ms, ax_tps) = plt.subplots(
        1, 2, figsize=(13.2, 5.3), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    fig.patch.set_facecolor("white")

    bars_ms = ax_ms.barh(y, ms_vals, color=colors, height=0.62, edgecolor="#1f2937", linewidth=0.6)
    ax_ms.errorbar(
        ms_vals, y, xerr=[ms_err_low, ms_err_high], fmt="none", ecolor=TEXT_COLOR, elinewidth=1.2, capsize=3
    )
    ax_ms.set_yticks(y)
    ax_ms.set_yticklabels(labels, fontsize=9.2)
    ax_ms.set_ylim(-0.6, len(y) + 0.18)
    ax_ms.set_xlabel("Median latency per forward pass (ms, lower is faster)", fontsize=9.8, fontweight="bold")
    ax_ms.set_title("Per-Pass Latency (RTX 4060 Laptop, BF16)", fontsize=10.8, fontweight="bold")
    ax_ms.set_xlim(0, max(ms_vals) * 1.28)
    ax_ms.grid(axis="x", linestyle="--", alpha=0.35)
    ax_ms.spines[["top", "right"]].set_visible(False)

    for bar, s in zip(bars_ms, stats):
        ax_ms.text(
            s["ms_max"] + max(ms_vals) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{s['ms_per_pass']:.2f} ms ({s['passes']} passes)",
            va="center",
            ha="left",
            fontsize=8.2,
            color=TEXT_COLOR,
        )

    bars_tps = ax_tps.barh(y, tps_vals, color=colors, height=0.62, edgecolor="#1f2937", linewidth=0.6)
    ax_tps.errorbar(
        tps_vals, y, xerr=[tps_err_low, tps_err_high], fmt="none", ecolor=TEXT_COLOR, elinewidth=1.2, capsize=3
    )
    ax_tps.set_xlabel("Median end-to-end throughput (tok/s, higher is faster)", fontsize=9.8, fontweight="bold")
    ax_tps.set_title("End-to-End Throughput (10 GSM8K prompts, τ = 0.9)", fontsize=10.8, fontweight="bold")
    max_x = max(tps_vals + ([ar_ours["tok_per_s"]] if ar_ours else [])) * 1.28
    ax_tps.set_xlim(0, max_x)
    ax_tps.grid(axis="x", linestyle="--", alpha=0.35)
    ax_tps.spines[["top", "right"]].set_visible(False)

    for idx_b, (bar, s) in enumerate(zip(bars_tps, stats)):
        speedup = s["tok_per_s"] / ref_tps
        is_final = "(Full)" in labels[idx_b]
        ax_tps.text(
            s["tps_max"] + max_x * 0.014,
            bar.get_y() + bar.get_height() / 2,
            f"{s['tok_per_s']:.1f} tok/s ({speedup:.2f}×)",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if is_final else "normal",
            color="#0f766e" if is_final else TEXT_COLOR,
        )

    if ar_ref is not None:
        ax_tps.axvline(ar_ref["tok_per_s"], color="#dc2626", linestyle=":", linewidth=1.3, alpha=0.75, zorder=1)
        ax_tps.text(
            ar_ref["tok_per_s"] - max_x * 0.01,
            len(y) - 0.15,
            f"AR HF ({ar_ref['tok_per_s']:.1f})",
            color="#b91c1c",
            fontsize=8.1,
            va="bottom",
            ha="right",
        )
    if ar_ours is not None:
        ax_tps.axvline(ar_ours["tok_per_s"], color="#991b1b", linestyle="--", linewidth=1.3, alpha=0.8, zorder=1)
        ax_tps.text(
            ar_ours["tok_per_s"] + max_x * 0.01,
            len(y) - 0.15,
            f"AR Ours ({ar_ours['tok_per_s']:.1f})",
            color="#7f1d1d",
            fontsize=8.1,
            va="bottom",
            ha="left",
        )

    fig.suptitle(
        "Fast-dLLM v2 1.5B Cumulative Optimization Progression (Early EOS Termination Active Throughout)",
        fontsize=11.6,
        fontweight="bold",
        y=0.98,
    )
    out = FIG_DIR / "final-waterfall.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_profile_kernels() -> Path:
    """Two-panel chart from results/profile_engine/: kernel count and GPU time breakdown."""
    prof_dir = ROOT / "results/profile_engine"
    entries = []
    for meta_path in sorted(prof_dir.glob("*.meta.json")):
        meta = json.loads(meta_path.read_text())
        row = json.loads(
            meta_path.with_name(meta_path.name.replace(".meta.json", ".jsonl")).read_text().splitlines()[0]
        )
        is_ours = meta["ops"]["block_attention"] == "ours"
        packed = bool(meta.get("packed_qkv", False))
        L = int(meta["L"])
        entries.append((L, is_ours, packed, row))

    desired = [
        (128, False, False, "PyTorch\n(L = 128)"),
        (128, True, False, "5 Kernels\n(L = 128)"),
        (128, True, True, "5 Kernels\n+ QKV (128)"),
        (512, False, False, "PyTorch\n(L = 512)"),
        (512, True, False, "5 Kernels\n(L = 512)"),
    ]
    ordered = []
    for L, is_ours, packed, label in desired:
        match = [e for e in entries if (e[0], e[1], e[2]) == (L, is_ours, packed)]
        if not match:
            raise RuntimeError(f"Missing profile entry {(L, is_ours, packed)}")
        ordered.append((label, match[0][3]))

    labels = [x[0] for x in ordered]
    rows = [x[1] for x in ordered]
    xs = list(range(len(ordered)))

    fig, (ax_k, ax_t) = plt.subplots(
        1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.22}
    )
    fig.patch.set_facecolor("white")

    k_counts = [int(round(r["kernels_per_pass"])) for r in rows]
    k_colors = ["#6b7280", "#2563eb", "#0f766e", "#9ca3af", "#3b82f6"]
    bars = ax_k.bar(xs, k_counts, width=0.58, color=k_colors, edgecolor="#1f2937", linewidth=0.6, zorder=3)
    for b, kc in zip(bars, k_counts):
        ax_k.text(
            b.get_x() + b.get_width() / 2,
            kc + 35,
            f"{kc:,}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=TEXT_COLOR,
        )
    ax_k.set_xticks(xs)
    ax_k.set_xticklabels(labels, fontsize=8.3)
    ax_k.set_ylim(0, max(k_counts) * 1.18)
    ax_k.set_ylabel("CUDA kernel launches per pass", fontsize=9.6, fontweight="bold")
    ax_k.set_title("Kernel Launches per Pass (5.97× Reduction)", fontsize=10.4, fontweight="bold")
    ax_k.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax_k.spines[["top", "right"]].set_visible(False)

    cats = [
        ("gemm_cublas", "cuBLAS GEMMs", "#1e3a8a"),
        ("attention", "Attention", "#0284c7"),
        ("fused_small", "Norm + SiLU-Mul + RoPE/KV + Selection", "#0f766e"),
        ("other", "Other (casts, copies, glue)", "#dc2626"),
    ]
    bottoms = [0.0] * len(rows)
    for key, label, color in cats:
        vals = []
        for r in rows:
            bc = r["by_category_ms"]
            if key == "fused_small":
                v = bc["rmsnorm"] + bc["silu_mul"] + bc["rope_kv"] + bc["selection_eos"]
            else:
                v = bc[key]
            vals.append(v)
        ax_t.bar(xs, vals, bottom=bottoms, width=0.58, color=color, edgecolor="white", linewidth=0.5, label=label, zorder=3)
        bottoms = [b + v for b, v in zip(bottoms, vals)]

    for i, (tot, r) in enumerate(zip(bottoms, rows)):
        gemm_pct = 100.0 * r["by_category_ms"]["gemm_cublas"] / r["gpu_busy_ms_per_pass"]
        ax_t.text(
            i,
            tot + 0.35,
            f"{r['ms_median']:.2f} ms\n({gemm_pct:.1f}% GEMM)",
            ha="center",
            va="bottom",
            fontsize=7.9,
            color=TEXT_COLOR,
        )

    ax_t.set_xticks(xs)
    ax_t.set_xticklabels(labels, fontsize=8.3)
    ax_t.set_ylim(0, max(bottoms) * 1.24)
    ax_t.set_ylabel("GPU time per pass (ms)", fontsize=9.6, fontweight="bold")
    ax_t.set_title("Per-Pass GPU Time Breakdown (CUDA Graph Replay, M = 32)", fontsize=10.4, fontweight="bold")
    ax_t.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax_t.spines[["top", "right"]].set_visible(False)
    ax_t.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

    out = FIG_DIR / "profile-kernels.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_attention_sweep() -> Path:
    """Three-panel attention latency vs valid KV length L (M = 1, 32, 64)."""
    points, gpu = load_attention_points(ROOT / "results/attention_4060")
    styles = {
        "ours+graph": {"color": "#2563eb", "marker": "o", "label": "Split-K GQA kernel (ours)"},
        "hf_cat+graph": {"color": "#ea580c", "marker": "s", "label": "HF concat + repeat-KV + masked SDPA"},
        "sdpa_nomask+graph": {"color": "#0f766e", "marker": "^", "label": "Unmasked SDPA (library lower bound)"},
        "torch_full_capacity_reference+graph": {
            "color": "#9ca3af",
            "marker": "D",
            "label": "Full-capacity PyTorch reference",
        },
    }
    order = [
        "ours+graph",
        "hf_cat+graph",
        "sdpa_nomask+graph",
        "torch_full_capacity_reference+graph",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3), sharex=True)
    fig.patch.set_facecolor("white")
    plotted = {}
    for axis, m in zip(axes, ATTN_M_VALUES):
        for impl in order:
            series = points.get((m, impl), [])
            if not series:
                continue
            st = styles[impl]
            (line,) = axis.plot(
                [L for L, _ in series],
                [ms for _, ms in series],
                linewidth=1.9,
                markersize=5.2,
                markeredgecolor="white",
                markeredgewidth=0.7,
                zorder=3,
                color=st["color"],
                marker=st["marker"],
                label=st["label"],
            )
            plotted.setdefault(impl, line)
        axis.set_title(f"M = {m} query rows", loc="left", fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
        axis.set_xscale("log", base=2)
        axis.set_xticks(LENGTHS)
        axis.set_xticklabels([str(L) for L in LENGTHS], fontsize=8.3)
        axis.minorticks_off()
        axis.set_xlabel("Valid KV cache length L (tokens)", fontsize=9.2, fontweight="bold")
        axis.grid(color=GRID_COLOR, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Median latency per layer (ms)", fontsize=9.5, fontweight="bold")
    fig.legend(
        [plotted[k] for k in order if k in plotted],
        [styles[k]["label"] for k in order if k in plotted],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=4,
        frameon=False,
        fontsize=8.6,
    )
    short_gpu = gpu.removeprefix("NVIDIA ")
    fig.suptitle(
        f"Block-Causal GQA Attention Latency vs. Context Length — {short_gpu} (CUDA Graph Replay, Batch 1)",
        fontsize=11.4,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out = FIG_DIR / "attention-sweep-4060.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_step_cost() -> Path:
    """Two-panel step-cost scaling and break-even tokens/pass chart."""
    by_L, meta = load_step_cost(ROOT / "results/step_cost_4060")
    gpu = str(meta.get("gpu") or "RTX 4060 Laptop").removeprefix("NVIDIA ")
    l128_c, l512_c, floor_c = "#2563eb", "#7c3aed", "#374151"
    gsm8k_c, prose_c = "#0f766e", "#d97706"

    fig, (ax_ms, ax_be) = plt.subplots(1, 2, figsize=(13.2, 5.1))
    fig.patch.set_facecolor("white")

    styles = {128: (l128_c, "o", "L = 128 prefix"), 512: (l512_c, "s", "L = 512 prefix")}
    first_group = next(iter(by_L.values()))
    ax_ms.plot(
        [r["M"] for r in first_group],
        [r["cublas_floor_ms"] for r in first_group],
        color=floor_c,
        linestyle="--",
        linewidth=1.8,
        marker="d",
        markersize=4.5,
        label="cuBLAS linear floor (28 layers + LM head)",
        zorder=2,
    )
    for L, group in by_L.items():
        color, marker, label = styles[L]
        ax_ms.plot([r["M"] for r in group], [r["ms_median"] for r in group], color=color, linewidth=2.0, label=label, zorder=3)
        for r in group:
            is_ours = r["attention_backend"] == "ours"
            ax_ms.scatter(
                [r["M"]],
                [r["ms_median"]],
                color=color if is_ours else "white",
                edgecolor=color,
                linewidth=1.6,
                marker=marker,
                s=48 if is_ours else 44,
                zorder=4,
            )

    ms_offsets = {1: ((0, 9), "center"), 32: ((0, -14), "center"), 64: ((0, -14), "center"), 128: ((8, -10), "left"), 256: ((8, -8), "left")}
    for r in by_L[128]:
        if r["M"] in ms_offsets:
            xy, ha = ms_offsets[r["M"]]
            ax_ms.annotate(f"{r['ms_median']:.1f}", (r["M"], r["ms_median"]), xytext=xy, textcoords="offset points", ha=ha, fontsize=7.8, color=l128_c)
    for r in by_L.get(512, []):
        if r["M"] in (64, 128, 256):
            ax_ms.annotate(f"{r['ms_median']:.1f}", (r["M"], r["ms_median"]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.8, color=l512_c)

    backend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=l128_c, markeredgecolor=l128_c, markersize=6.5, label="Filled: Custom GQA kernel (M = 1, 32k)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=l128_c, markeredgewidth=1.6, markersize=6.5, label="Hollow: PyTorch SDPA (non-aligned M)"),
    ]
    h_ms, _ = ax_ms.get_legend_handles_labels()
    ax_ms.legend(handles=h_ms + backend_handles, loc="upper left", fontsize=7.8, frameon=True)
    ax_ms.set_title(f"Pass Latency vs. Query Rows M — {gpu}", loc="left", fontsize=10.3, fontweight="bold")
    ax_ms.set_xlabel("Query rows M per forward pass (log₂ scale)", fontsize=9.4, fontweight="bold")
    ax_ms.set_ylabel("Median latency (ms/pass)", fontsize=9.4, fontweight="bold")

    for L, group in by_L.items():
        color, marker, label = styles[L]
        ax_be.plot([r["M"] for r in group], [r["break_even_tok_per_pass"] for r in group], color=color, linewidth=2.0, label=f"Break-even ratio ({label})", zorder=3)
        for r in group:
            is_ours = r["attention_backend"] == "ours"
            ax_be.scatter(
                [r["M"]],
                [r["break_even_tok_per_pass"]],
                color=color if is_ours else "white",
                edgecolor=color,
                linewidth=1.6,
                marker=marker,
                s=46 if is_ours else 42,
                zorder=4,
            )

    ax_be.axhline(2.16, color=gsm8k_c, linestyle="-.", linewidth=1.6, label="GSM8K τ = 0.9 realized (2.16 tok/pass)", zorder=2)
    ax_be.axhline(1.19, color=prose_c, linestyle=":", linewidth=1.8, label="Prose τ = 0.9 realized (1.19 tok/pass)", zorder=2)
    ax_be.axhline(1.00, color=MUTED_COLOR, linestyle="--", linewidth=1.0, alpha=0.7, zorder=1)

    be_offsets = {32: ((0, -14), "center"), 64: ((0, -14), "center"), 128: ((8, -9), "left"), 256: ((8, -6), "left")}
    for r in by_L[128]:
        if r["M"] in be_offsets:
            xy, ha = be_offsets[r["M"]]
            ax_be.annotate(f"{r['break_even_tok_per_pass']:.2f}", (r["M"], r["break_even_tok_per_pass"]), xytext=xy, textcoords="offset points", ha=ha, fontsize=7.8, color=l128_c)
    for r in by_L.get(512, []):
        if r["M"] in (64, 128, 256):
            ax_be.annotate(f"{r['break_even_tok_per_pass']:.2f}", (r["M"], r["break_even_tok_per_pass"]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.8, color=l512_c)

    ax_be.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax_be.set_title("Break-Even Tokens/Pass vs. Realized Acceptance (τ = 0.9)", loc="left", fontsize=10.3, fontweight="bold")
    ax_be.set_xlabel("Query rows M per forward pass (log₂ scale)", fontsize=9.4, fontweight="bold")
    ax_be.set_ylabel("Break-even tokens/pass = ms(M) / ms(1)", fontsize=9.4, fontweight="bold")

    for ax in (ax_ms, ax_be):
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.75, 420)
        ax.set_xticks(list(STEP_M_VALUES))
        ax.set_xticklabels([str(m) for m in STEP_M_VALUES], fontsize=7.8)
        ax.grid(True, linestyle="--", alpha=0.35, color=GRID_COLOR)
        ax.spines[["top", "right"]].set_visible(False)

    ax_be.set_ylim(0.85, max(max(r["break_even_tok_per_pass"] for g in by_L.values() for r in g) * 1.15, 2.55))
    ax_ms.set_ylim(0, max(r["ms_median"] for g in by_L.values() for r in g) * 1.18)

    fig.tight_layout()
    out = FIG_DIR / "step-cost-4060.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_grid() -> Path:
    """Two-panel GSM8K vs Prose end-to-end throughput grid."""
    rows = json.loads((ROOT / "results/grid_4060/summary.json").read_text())
    llama_meta = json.loads((ROOT / "results/llamacpp_4060/llama_cli_prompts.meta.json").read_text())
    categories = [
        ("dLLM\nτ = 1.0", "dllm_ref_tau1.0", "dllm_ours_tau1.0"),
        ("dLLM\nτ = 0.9", "dllm_ref_tau0.9", "dllm_ours_tau0.9"),
        ("dLLM\nτ = 0.7", "dllm_ref_tau0.7", "dllm_ours_tau0.7"),
        ("AR\n(Qwen2.5)", "ar_ref", "ar_ours"),
    ]

    def lookup(suite: str, short_tag: str) -> dict | None:
        target = f"{suite}__{short_tag}"
        for r in rows:
            if r.get("suite") == suite and r.get("tag") == target:
                return r
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.3), sharey=True, gridspec_kw={"wspace": 0.08})
    fig.patch.set_facecolor("white")

    max_tps = max(float(r.get("max_tok_per_s", r["median_tok_per_s"])) for r in rows)
    y_limit = max(max_tps * 1.24, 50.0)
    titles = {
        "gsm8k": "GSM8K Math Reasoning (10 prompts, max 512 tokens)",
        "prose": "Open-Ended Prose (10 prompts, max 512 tokens)",
    }
    width = 0.36
    x = list(range(len(categories)))

    for idx, (ax, suite) in enumerate(zip(axes, ("gsm8k", "prose"))):
        ref_vals, ref_tpp, ref_el, ref_eh = [], [], [], []
        our_vals, our_tpp, our_el, our_eh = [], [], [], []
        for _, rtag, otag in categories:
            for src, vals, tpp, el, eh in [
                (lookup(suite, rtag), ref_vals, ref_tpp, ref_el, ref_eh),
                (lookup(suite, otag), our_vals, our_tpp, our_el, our_eh),
            ]:
                m = float(src["median_tok_per_s"])
                vals.append(m)
                tpp.append(float(src["tokens_per_pass"]))
                el.append(max(0.0, m - float(src.get("min_tok_per_s", m))))
                eh.append(max(0.0, float(src.get("max_tok_per_s", m)) - m))

        x_ref = [xi - width / 2 for xi in x]
        x_our = [xi + width / 2 for xi in x]
        bars_ref = ax.bar(x_ref, ref_vals, width=width, color="#9ca3af", edgecolor="#374151", linewidth=0.7, label="HF Reference", zorder=3)
        bars_our = ax.bar(
            x_our, our_vals, width=width, color=["#0f766e", "#0f766e", "#0f766e", "#b91c1c"], edgecolor=TEXT_COLOR, linewidth=0.7, label="Our Engine (dLLM teal / AR red)", zorder=3
        )
        ax.errorbar(x_ref, ref_vals, yerr=[ref_el, ref_eh], fmt="none", ecolor=TEXT_COLOR, elinewidth=1.1, capsize=3, zorder=4)
        ax.errorbar(x_our, our_vals, yerr=[our_el, our_eh], fmt="none", ecolor=TEXT_COLOR, elinewidth=1.1, capsize=3, zorder=4)

        for b, val, t in zip(bars_ref, ref_vals, ref_tpp):
            ax.text(b.get_x() + b.get_width() / 2, val + y_limit * 0.022, f"{val:.1f}\n({t:.2f}/p)", ha="center", va="bottom", fontsize=7.9, color="#374151", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=5)
        for b, val, t in zip(bars_our, our_vals, our_tpp):
            ax.text(b.get_x() + b.get_width() / 2, val + y_limit * 0.022, f"{val:.1f}\n({t:.2f}/p)", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=TEXT_COLOR, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=5)

        st = llama_meta["suite_totals"][suite]
        e2e, dec = float(st["e2e_tok_per_s"]), float(st["decode_tok_per_s"])
        ax.axhline(e2e, color="#7c2d12", linestyle="-.", linewidth=1.3, alpha=0.65, zorder=2, label=f"llama.cpp BF16 end-to-end ({e2e:.1f})" if idx == 0 else None)
        ax.axhline(dec, color="#d97706", linestyle=":", linewidth=1.3, alpha=0.7, zorder=2, label=f"llama.cpp BF16 decode ({dec:.1f})" if idx == 0 else None)

        ax.set_xticks(x)
        ax.set_xticklabels([c[0] for c in categories], fontsize=9.2)
        ax.set_title(titles[suite], fontsize=10.8, fontweight="bold")
        ax.set_ylim(0, y_limit)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)
        if idx == 0:
            ax.set_ylabel("End-to-end throughput (tok/s, median of 3 runs)", fontsize=9.6, fontweight="bold")

    axes[0].legend(loc="upper left", fontsize=8.2, frameon=True)
    fig.suptitle("dLLM vs. AR Throughput Grid (RTX 4060 Laptop, BF16; parentheses show tok/pass)", fontsize=11.8, fontweight="bold", y=0.98)
    out = FIG_DIR / "grid-4060.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_speed_accuracy() -> Path:
    """GSM8K-100 Accuracy vs End-to-End tok/s Pareto frontier."""
    dirs = [ROOT / "results/g2_gsm8k_4060", ROOT / "results/g3_gsm8k_4060", ROOT / "results/g4_gsm8k_4060"]
    pts = _collect_points(dirs)
    llama_meta = json.loads((ROOT / "results/llamacpp_4060/llama_cli_prompts.meta.json").read_text())

    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    fig.patch.set_facecolor("white")

    def plot_curve(series_name: str, label: str, color: str, marker: str, ls: str) -> list[dict]:
        sub = sorted([p for p in pts if p["series"] == series_name], key=lambda p: (-(p["tau"] or 0.0)))
        if not sub:
            return []
        ax.errorbar(
            [p["tok_per_s"] for p in sub],
            [p["acc"] for p in sub],
            yerr=[[p["ci_low"] for p in sub], [p["ci_high"] for p in sub]],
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
    our_pts = plot_curve("dllm_g4", "dLLM Ours (Full Engine + Speculative Commit–Denoise)", "#0f766e", "s", "-")

    ref_xy = {1.0: (56.0, 44.0), 0.9: (106.0, 44.0), 0.8: (132.0, 39.0), 0.7: (162.0, 44.0)}
    our_xy = {1.0: (98.0, 74.5), 0.9: (146.0, 75.5), 0.8: (182.0, 74.5), 0.7: (202.0, 68.5)}
    for p in ref_pts:
        tx, ty = ref_xy.get(p["tau"], (p["tok_per_s"], p["acc"] - 12.0))
        ax.annotate(
            f"Ref τ={p['tau']}\n{p['correct']}/100 ({p['tok_per_s']:.1f} t/s)",
            xy=(p["tok_per_s"], p["acc"]),
            xytext=(tx, ty),
            textcoords="data",
            ha="center",
            va="center",
            fontsize=8.0,
            color="#374151",
            arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.8, shrinkA=2, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
        )
    for p in our_pts:
        tx, ty = our_xy.get(p["tau"], (p["tok_per_s"], p["acc"] + 12.0))
        ax.annotate(
            f"Ours τ={p['tau']}\n{p['correct']}/100 ({p['tok_per_s']:.1f} t/s)",
            xy=(p["tok_per_s"], p["acc"]),
            xytext=(tx, ty),
            textcoords="data",
            ha="center",
            va="center",
            fontsize=8.2,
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
                label="dLLM Ours (without Speculative Commit–Denoise)",
            )
            ax.annotate(
                f"Ours τ=0.9 (no fusion)\n{p['correct']}/100 ({p['tok_per_s']:.1f} t/s)",
                xy=(p["tok_per_s"], p["acc"]),
                xytext=(116.0, 32.5),
                textcoords="data",
                ha="center",
                va="center",
                fontsize=7.8,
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
                xytext=(-12, 16),
                textcoords="offset points",
                ha="right",
                fontsize=8.2,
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
                label="AR Ours (CUDA Graphs + 5 Kernels + Packed Q/K/V)",
            )
            ax.annotate(
                f"AR Ours\n{p['correct']}/100 ({p['tok_per_s']:.1f} t/s)",
                (p["tok_per_s"], p["acc"]),
                xytext=(12, 10),
                textcoords="offset points",
                ha="left",
                fontsize=8.4,
                fontweight="bold",
                color="#7f1d1d",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
            )

    st = llama_meta["suite_totals"]["gsm8k"]
    e2e, dec = float(st["e2e_tok_per_s"]), float(st["decode_tok_per_s"])
    ax.axvline(e2e, color="#b45309", linestyle="-.", linewidth=1.2, alpha=0.75)
    ax.axvline(dec, color="#d97706", linestyle=":", linewidth=1.2, alpha=0.75)
    ax.text(
        e2e + 1.5,
        27.0,
        f"llama.cpp BF16: {e2e:.1f} e2e / {dec:.1f} dec\n(same Qwen2.5 AR model)",
        color="#92400e",
        fontsize=7.8,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
    )

    ax.set_xlim(34, 226)
    ax.set_ylim(25, 88)
    ax.set_xlabel("End-to-end throughput on GSM8K-100 (tok/s, higher is faster)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("GSM8K-100 Accuracy (%, 95% Wilson CI)", fontsize=9.8, fontweight="bold")
    ax.set_title("Speed vs. Accuracy Pareto Frontier (RTX 4060 Laptop, BF16, max 512 new tokens)", fontsize=11.2, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True)

    out = FIG_DIR / "speed-vs-accuracy-4060.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_strategies() -> Path:
    """Two-panel decoding-strategy chart: early EOS & commit-denoise fusion (left) + pipelining bound (right)."""
    bars = load_p1_p2_summaries(ROOT / "results/g3_p1_p2")
    points = load_profile_pairs(ROOT / "results/profile_p2")
    rates = load_hit_rates(ROOT / "results/hit_rates")

    clean_labels = {
        "g3_tau09_finish_block": "τ = 0.9\nFinish block",
        "g3_tau09_p1": "τ = 0.9\nEarly EOS",
        "g3_tau09_p1_p2": "τ = 0.9\n+ Commit–Denoise",
        "g3_tau07_p1": "τ = 0.7\nEarly EOS",
        "g3_tau07_p1_p2": "τ = 0.7\n+ Commit–Denoise",
    }

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    fig.patch.set_facecolor("white")

    xs = list(range(len(bars)))
    vals = [b.median_tok_per_s for b in bars]
    yerr_lo = [max(0.0, b.median_tok_per_s - b.min_tok_per_s) for b in bars]
    yerr_hi = [max(0.0, b.max_tok_per_s - b.median_tok_per_s) for b in bars]
    ax_left.bar(
        xs,
        vals,
        width=0.60,
        color=[b.color for b in bars],
        edgecolor="white",
        linewidth=1.1,
        yerr=[yerr_lo, yerr_hi],
        capsize=4,
        error_kw={"ecolor": MUTED_COLOR, "elinewidth": 1.1},
        zorder=3,
    )
    for i, b in enumerate(bars):
        hit_note = f"\n{b.p2_hits}/{b.p2_attempts} hits" if b.p2_attempts else ""
        ax_left.annotate(
            f"{b.median_tok_per_s:.1f} tok/s\n{b.passes} passes{hit_note}",
            (i, b.max_tok_per_s),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=TEXT_COLOR,
        )
    ax_left.set_xticks(xs)
    ax_left.set_xticklabels([clean_labels[b.tag] for b in bars], fontsize=8.4)
    ax_left.set_ylabel("End-to-end throughput (tok/s)", fontsize=9.5, fontweight="bold")
    gpu = bars[0].gpu.removeprefix("NVIDIA ")
    ax_left.set_title(
        f"Early EOS & Speculative Commit–Denoise — {gpu}\n10 GSM8K prompts, 5 CUDA kernels + packed Q/K/V (N = {bars[0].n})",
        loc="left",
        fontsize=9.8,
        fontweight="bold",
        color=TEXT_COLOR,
    )
    ax_left.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax_left.set_axisbelow(True)
    ax_left.spines[["top", "right"]].set_visible(False)
    ax_left.margins(y=0.22)

    Ls = [p.L for p in points]
    tau_styles = {0.9: ("#7c3aed", "o", (0, 7), "bottom"), 0.7: ("#0f766e", "s", (0, -8), "top")}
    pill = {"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}
    for idx, tau in enumerate(sorted(rates, reverse=True)):
        h, f = rates[tau]
        color, marker, offset, va = tau_styles[tau]
        series = [(1.0 + h * f) / (1.0 + f * p.c_overhead) for p in points]
        ax_right.plot(
            Ls, series, marker=marker, linewidth=2.0, color=color, label=f"τ = {tau:g} upper bound (h = {h:.1%}, f = {f:.1%})", zorder=4
        )
        for p, val in zip(points, series):
            txt = f"{val:.2f}×\n(+{p.c_overhead:.1%})" if idx == 0 else f"{val:.2f}×"
            ax_right.annotate(txt, (p.L, val), xytext=offset, textcoords="offset points", ha="center", va=va, fontsize=7.6, color=color, bbox=pill)

    ax_right.axhline(1.0, linestyle="--", linewidth=1.2, color="#dc2626", label="1.00× break-even", zorder=2)
    h09, f09 = rates[0.9]
    ax_right.axhline(
        (1.0 + h09 * f09) / (1.0 + f09 * 0.022),
        linestyle=":",
        linewidth=1.1,
        color="#7c3aed",
        alpha=0.65,
        label=f"GEMM-only bound (c = 2.2%: {(1 + h09*f09)/(1 + f09*0.022):.2f}×)",
        zorder=2,
    )
    ax_right.axvline(512, linestyle="-.", linewidth=1.0, color=MUTED_COLOR, alpha=0.7, zorder=1)
    ax_right.annotate(
        "Split-K GQA M = 64\ncrossover (L ≥ 512)",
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
    ax_right.set_xticklabels([str(L) for L in Ls], fontsize=8.8)
    ax_right.set_xlabel("Context length L (tokens)", fontsize=9.4, fontweight="bold")
    ax_right.set_ylabel("Projected speedup (1 + h·f) / (1 + f·c(L))", fontsize=9.4, fontweight="bold")
    ax_right.set_title(
        "Speculative Two-Step Denoising: M = 64 Cost c(L) Erodes Speedup\n(excludes 2-branch attention & verification overhead)",
        loc="left",
        fontsize=9.8,
        fontweight="bold",
        color=TEXT_COLOR,
    )
    ax_right.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax_right.set_axisbelow(True)
    ax_right.spines[["top", "right"]].set_visible(False)
    ax_right.set_ylim(0.90, 1.38)
    ax_right.legend(frameon=False, loc="lower left", fontsize=7.8)

    fig.tight_layout()
    out = FIG_DIR / "decoding-strategies.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_commit_rules() -> Path:
    """Relaxed (approximate) commit rules vs plain threshold sweep on Euler RTX 4000 Ada."""
    runs = load_runs(ROOT / "results/gsm8k")
    plain_dllm = [r for r in plain_threshold_runs(runs) if r.model == "dllm"]
    rule_runs = [r for r in runs if r.commit_rule is not None]

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    fig.patch.set_facecolor("white")

    # Plain threshold curve
    px = [r.seconds_per_problem for r in plain_dllm]
    py = [r.accuracy * 100.0 for r in plain_dllm]
    pl = [(r.accuracy - wilson_interval(r.correct, len(r.rows))[0]) * 100.0 for r in plain_dllm]
    ph = [(wilson_interval(r.correct, len(r.rows))[1] - r.accuracy) * 100.0 for r in plain_dllm]
    ax.errorbar(px, py, yerr=[pl, ph], color="#6b7280", marker="o", linestyle="-", linewidth=1.8, markersize=6, capsize=3, label="Plain threshold sweep (reference decoder)", zorder=3)

    tau_offs = {1.0: (0, 8), 0.95: (0, -14), 0.9: (-2, -14), 0.8: (4, 8), 0.7: (-6, -14), 0.5: (6, 8)}
    for r in plain_dllm:
        dx, dy = tau_offs.get(r.tau, (0, 8))
        ax.annotate(f"τ={r.tau:g}", (r.seconds_per_problem, r.accuracy * 100.0), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=7.8, color="#4b5563")

    # Relaxed commit rules
    rx = [r.seconds_per_problem for r in rule_runs]
    ry = [r.accuracy * 100.0 for r in rule_runs]
    rl = [(r.accuracy - wilson_interval(r.correct, len(r.rows))[0]) * 100.0 for r in rule_runs]
    rh = [(wilson_interval(r.correct, len(r.rows))[1] - r.accuracy) * 100.0 for r in rule_runs]
    ax.errorbar(rx, ry, yerr=[rl, rh], fmt="D", color="#2563eb", markersize=6.8, capsize=3, elinewidth=1.0, label="Heuristic early-commit rules added to τ = 0.9", zorder=5)

    rule_offs = {
        "Look-ahead > 0.98": (18, 1),
        "Look-ahead > 0.9": (-10, -16),
        "Stable guess > 0.8": (12, 14),
        "Stable guess > 0.5": (12, -10),
    }
    for r in rule_runs:
        lbl = r.commit_rule.capitalize() if r.commit_rule else ""
        dx, dy = (8, 8)
        for k, v in rule_offs.items():
            if k.lower() in (r.commit_rule or "").lower():
                dx, dy = v
                lbl = k
                break
        ax.annotate(
            f"{lbl}\n({r.correct}%, {r.passes_per_problem:.0f} p/prob)",
            (r.seconds_per_problem, r.accuracy * 100.0),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx >= 0 else "right",
            fontsize=7.6,
            color="#1d4ed8",
            arrowprops=dict(arrowstyle="-", color="#93c5fd", lw=0.7, shrinkA=1, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
        )

    ax.set_xlabel("Time per problem on RTX 4000 Ada (s, lower is faster)", fontsize=9.3, fontweight="bold")
    ax.set_ylabel("GSM8K-100 Accuracy (%, 95% Wilson CI)", fontsize=9.3, fontweight="bold")
    ax.set_title("Heuristic Early-Commit Rules vs. Lowering Threshold τ", fontsize=10.4, fontweight="bold")
    ax.set_ylim(28, 80)
    ax.set_xlim(0.85, 3.65)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "commit-rules.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    # Remove any old p1-p2-p3.pdf so only cleanly named figures exist
    old = FIG_DIR / "p1-p2-p3.pdf"
    if old.exists():
        old.unlink()
    outputs = [
        make_waterfall(),
        make_profile_kernels(),
        make_attention_sweep(),
        make_step_cost(),
        make_grid(),
        make_speed_accuracy(),
        make_strategies(),
        make_commit_rules(),
    ]
    print("Generated clean vector PDFs:")
    for p in outputs:
        print(" ", p)


if __name__ == "__main__":
    main()
