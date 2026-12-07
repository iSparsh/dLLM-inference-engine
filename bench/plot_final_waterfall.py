"""Plot the final cumulative engine waterfall from HF Reference through G4 (5-op + Packed + P2).

Reads repeat JSONL + meta sidecars from `results/waterfall/` and `results/g3_p1_p2/`
(and optionally `results/grid_4060/` for AR reference / G4 final re-check), verifies
identical 10-prompt GSM8K tau=0.9 slices, and renders a two-panel figure comparing
median ms/pass (with repeat range) and end-to-end tok/s across every optimization step.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dllm.results import gpu_family


DEFAULT_STAGES = [
    ("waterfall", "reference", "HF Reference\n(generate, dynamic KV)"),
    ("waterfall", "stage1_graphs", "Stage 1: Static Cache\n+ CUDA Graphs (stock)"),
    ("waterfall", "k1_silu", "+ K1 SelectCommit\n+ SiLU*Mul"),
    ("waterfall", "k1_silu_rope", "+ RoPE + KV Write"),
    ("waterfall", "k1_silu_rope_k2", "+ K2 Block Attention\n(drop buckets)"),
    ("waterfall", "all_5_ops", "+ Add + RMSNorm\n(all 5 CUDA ops)"),
    ("waterfall", "all_5_ops_packed_qkv", "+ Packed QKV\n(G2 Final)"),
    ("g3_p1_p2", "g3_tau09_p1_p2", "+ P2 Speculative Commit\n(G4 Final)"),
]


def summarize_tag(folder: Path, tag: str) -> dict | None:
    """Compute repeat-level median/min/max stats for one exact tag in a results dir."""
    if not folder.exists():
        return None
    per_repeat: dict[int | str, tuple[dict, list[dict]]] = {}
    metas = sorted(folder.glob("*.meta.json"), key=lambda p: (p.stat().st_mtime, p.name))
    for idx, meta_path in enumerate(metas):
        jsonl_path = meta_path.with_name(meta_path.name.removesuffix(".meta.json") + ".jsonl")
        if not jsonl_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        if meta.get("tag") != tag:
            continue
        rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
        if not rows:
            continue
        rep = meta.get("repeat")
        rep_key: int | str = int(rep) if rep is not None else f"__none_{idx}"
        per_repeat[rep_key] = (meta, rows)

    if not per_repeat:
        return None

    items = list(per_repeat.values())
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

    ms_per_pass: list[float] = []
    tok_per_s: list[float] = []
    total_tokens_list: list[int] = []
    total_passes_list: list[int] = []
    for _, rows in items:
        toks = sum(int(r["gen_tokens"]) for r in rows)
        passes = sum(int(r["passes"]) for r in rows)
        ms = sum(float(r["ms_total"]) for r in rows)
        total_tokens_list.append(toks)
        total_passes_list.append(passes)
        ms_per_pass.append(ms / passes)
        tok_per_s.append(toks * 1000.0 / ms)

    return {
        "tag": tag,
        "repeats": len(items),
        "prompt_count": len(ref_rows),
        "prompt_ids": ref_ids,
        "tau": ref_meta.get("tau"),
        "max_new_tokens": ref_meta.get("max_new_tokens"),
        "gpu": ref_meta.get("gpu"),
        "tokens": int(round(statistics.median(total_tokens_list))),
        "passes": int(round(statistics.median(total_passes_list))),
        "ms_per_pass": statistics.median(ms_per_pass),
        "ms_min": min(ms_per_pass),
        "ms_max": max(ms_per_pass),
        "tok_per_s": statistics.median(tok_per_s),
        "tps_min": min(tok_per_s),
        "tps_max": max(tok_per_s),
    }


def build_final_waterfall(
    results_root: Path = Path("results"),
    out_path: Path = Path("docs/report/final-waterfall.png"),
) -> Path:
    """Load waterfall + P2 stages and render docs/report/final-waterfall.png."""
    stages: list[tuple[str, dict]] = []
    for sub, tag, label in DEFAULT_STAGES:
        stat = summarize_tag(results_root / sub, tag)
        if stat is not None:
            stages.append((label, stat))

    # Optional P2 final refresh from grid_4060 if g3_p1_p2 isn't present or as extra check.
    if not any(tag == "g3_tau09_p1_p2" for _, tag, _ in DEFAULT_STAGES if summarize_tag(results_root / "g3_p1_p2", tag)):
        grid_p2 = summarize_tag(results_root / "grid_4060", "gsm8k__dllm_ours_tau0.9")
        if grid_p2 is not None:
            stages.append(("+ P2 Speculative Commit\n(G4 Final)", grid_p2))

    if not stages:
        raise RuntimeError(f"No waterfall stage runs found under {results_root}")

    ref_stat = stages[0][1]
    for label, st in stages[1:]:
        if st["prompt_count"] != ref_stat["prompt_count"] or (
            st["prompt_ids"] and ref_stat["prompt_ids"] and st["prompt_ids"] != ref_stat["prompt_ids"]
        ):
            raise ValueError(f"Waterfall stage {label!r} prompt slice mismatch vs baseline")
        for field in ("tau", "max_new_tokens", "gpu"):
            ref_val, val = ref_stat[field], st[field]
            cmp_ref = gpu_family(ref_val) if field == "gpu" else ref_val
            cmp_val = gpu_family(val) if field == "gpu" else val
            if cmp_val != cmp_ref:
                raise ValueError(
                    f"Waterfall stage {label!r} {field} mismatch ({ref_val!r} vs {val!r})"
                )

    labels = [lbl for lbl, _ in stages][::-1]
    stats = [st for _, st in stages][::-1]
    y = list(range(len(stages)))

    ms_vals = [s["ms_per_pass"] for s in stats]
    ms_err_low = [s["ms_per_pass"] - s["ms_min"] for s in stats]
    ms_err_high = [s["ms_max"] - s["ms_per_pass"] for s in stats]

    tps_vals = [s["tok_per_s"] for s in stats]
    tps_err_low = [s["tok_per_s"] - s["tps_min"] for s in stats]
    tps_err_high = [s["tps_max"] - s["tok_per_s"] for s in stats]

    ref_tps = next((s["tok_per_s"] for lbl, s in stages if "HF Reference" in lbl), tps_vals[-1])
    ar_ref = summarize_tag(results_root / "grid_4060", "gsm8k__ar_ref")
    ar_ours = summarize_tag(results_root / "grid_4060", "gsm8k__ar_ours")

    colors = []
    for lbl in labels:
        if "HF Reference" in lbl:
            colors.append("#6b7280")
        elif "Stage 1" in lbl:
            colors.append("#4b8bbe")
        elif "G4 Final" in lbl:
            colors.append("#0f766e")
        else:
            colors.append("#2563eb")

    fig, (ax_ms, ax_tps) = plt.subplots(
        1, 2, figsize=(13.6, 5.8), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    fig.patch.set_facecolor("white")

    # Left: ms/pass
    bars_ms = ax_ms.barh(y, ms_vals, color=colors, height=0.62, edgecolor="#1f2937", linewidth=0.6)
    ax_ms.errorbar(
        ms_vals,
        y,
        xerr=[ms_err_low, ms_err_high],
        fmt="none",
        ecolor="#111827",
        elinewidth=1.2,
        capsize=3,
    )
    ax_ms.set_yticks(y)
    ax_ms.set_yticklabels(labels, fontsize=9.5)
    ax_ms.set_ylim(-0.6, len(y) + 0.15)
    ax_ms.set_xlabel("Median ms per forward pass (lower is faster)", fontsize=10, fontweight="bold")
    ax_ms.set_title("Per-Pass Latency (RTX 4060 Laptop, BF16)", fontsize=11, fontweight="bold")
    ax_ms.set_xlim(0, max(ms_vals) * 1.24)
    ax_ms.grid(axis="x", linestyle="--", alpha=0.35)
    ax_ms.spines["top"].set_visible(False)
    ax_ms.spines["right"].set_visible(False)

    for bar, s in zip(bars_ms, stats):
        ax_ms.text(
            s["ms_max"] + max(ms_vals) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{s['ms_per_pass']:.2f} ms  ({s['passes']}p)",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#111827",
        )

    # Right: end-to-end tok/s
    bars_tps = ax_tps.barh(y, tps_vals, color=colors, height=0.62, edgecolor="#1f2937", linewidth=0.6)
    ax_tps.errorbar(
        tps_vals,
        y,
        xerr=[tps_err_low, tps_err_high],
        fmt="none",
        ecolor="#111827",
        elinewidth=1.2,
        capsize=3,
    )
    ax_tps.set_xlabel("Median end-to-end throughput (tok/s, higher is faster)", fontsize=10, fontweight="bold")
    ax_tps.set_title("End-to-End Throughput (10 GSM8K prompts, tau = 0.9)", fontsize=11, fontweight="bold")
    max_x = max(tps_vals + ([ar_ours["tok_per_s"]] if ar_ours else [])) * 1.26
    ax_tps.set_xlim(0, max_x)
    ax_tps.grid(axis="x", linestyle="--", alpha=0.35)
    ax_tps.spines["top"].set_visible(False)
    ax_tps.spines["right"].set_visible(False)

    for bar, s in zip(bars_tps, stats):
        speedup = s["tok_per_s"] / ref_tps if ref_tps else 1.0
        ax_tps.text(
            s["tps_max"] + max_x * 0.014,
            bar.get_y() + bar.get_height() / 2,
            f"{s['tok_per_s']:.1f} tok/s ({speedup:.2f}x)",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold" if "G4 Final" in labels[bars_tps.index(bar)] else "normal",
            color="#0f766e" if "G4 Final" in labels[bars_tps.index(bar)] else "#111827",
        )

    if ar_ref is not None:
        ax_tps.axvline(ar_ref["tok_per_s"], color="#dc2626", linestyle=":", linewidth=1.3, alpha=0.75, zorder=1)
        ax_tps.text(
            ar_ref["tok_per_s"] - max_x * 0.01,
            len(y) - 0.15,
            f"AR HF ({ar_ref['tok_per_s']:.1f})",
            color="#b91c1c",
            fontsize=8.2,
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
            fontsize=8.2,
            va="bottom",
            ha="left",
        )

    fig.suptitle(
        "Fast-dLLM v2 1.5B Optimization Waterfall (P1 early-stop active since Stage 1)",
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
    p.add_argument("--results-root", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("docs/report/final-waterfall.png"))
    a = p.parse_args()
    out = build_final_waterfall(a.results_root, a.out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
