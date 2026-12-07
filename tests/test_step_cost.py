"""CPU unit tests for bench/run_step_cost.py and bench/plot_step_cost.py."""

import json
from pathlib import Path

import pytest

from bench.plot_step_cost import load_step_cost, plot_step_cost
from bench.run_step_cost import M_VALUES, summarize_step_cost


def test_summarize_step_cost_break_even_ratio() -> None:
    rows = []
    for L in (128, 512):
        base = 12.0 if L == 128 else 12.5
        for i, m in enumerate(M_VALUES):
            rows.append(
                {
                    "M": m,
                    "L": L,
                    "total_kv": L + m,
                    "block_size": 1 if m == 1 else 32,
                    "attention_backend": "ours" if (m == 1 or m % 32 == 0) else "torch",
                    "ms_median": round(base + 0.5 * i, 3),
                    "ms_iqr": 0.05,
                    "cublas_floor_ms": round(11.5 + 0.3 * i, 3),
                    "cublas_floor_iqr_ms": 0.04,
                }
            )
    grouped = summarize_step_cost(rows)
    assert list(grouped) == [128, 512]
    assert grouped[128][0]["break_even_tok_per_pass"] == pytest.approx(1.0)
    assert grouped[512][0]["break_even_tok_per_pass"] == pytest.approx(1.0)
    assert grouped[128][-1]["break_even_tok_per_pass"] == pytest.approx((12.0 + 5.5) / 12.0, abs=1e-4)


def test_plot_step_cost_renders_png(tmp_path: Path) -> None:
    res_dir = tmp_path / "step_cost"
    res_dir.mkdir()
    uid = "test_run"
    (res_dir / f"{uid}.meta.json").write_text(json.dumps({"gpu": "NVIDIA GeForce RTX 4060 Laptop GPU"}))
    rows = []
    for L in (128, 512):
        base = 13.0 if L == 128 else 13.6
        for i, m in enumerate(M_VALUES):
            ms = base + 0.6 * i
            rows.append(
                {
                    "M": m,
                    "L": L,
                    "total_kv": L + m,
                    "block_size": 1 if m == 1 else 32,
                    "attention_backend": "ours" if (m == 1 or m % 32 == 0) else "torch",
                    "ms_median": ms,
                    "ms_iqr": 0.05,
                    "cublas_floor_ms": 12.5 + 0.4 * i,
                    "cublas_floor_iqr_ms": 0.04,
                    "break_even_tok_per_pass": round(ms / base, 4),
                }
            )
    (res_dir / f"{uid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    loaded, meta = load_step_cost(res_dir)
    assert meta["gpu"].endswith("Laptop GPU")
    assert len(loaded[128]) == len(M_VALUES)

    out_png = tmp_path / "step-cost.png"
    assert plot_step_cost(res_dir, out_png) == out_png
    assert out_png.exists() and out_png.stat().st_size > 1000
