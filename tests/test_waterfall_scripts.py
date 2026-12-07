"""CPU-only tests for the G2 waterfall runner and the two plotting scripts."""

import json
from pathlib import Path

import pytest

from bench.plot_attention_sweep import load_attention_points, plot_attention_sweep
from bench.plot_waterfall import plot_waterfall
from bench.run_waterfall import (
    load_waterfall_runs,
    print_waterfall_table,
    summarize_waterfall,
)

GPU = "NVIDIA GeForce RTX 4060 Laptop GPU"
LENGTHS = [128, 256, 512, 1024, 2048, 4096]


def write_run(
    folder: Path,
    run_id: str,
    rows: list[dict],
    *,
    tag: str | None = None,
    repeat: int = 1,
    gpu: str = GPU,
    bucket: int | None = 256,
    captures: object = True,
    packed_qkv: bool = False,
) -> Path:
    """Write a ResultWriter-shaped meta/jsonl pair."""
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        "gpu": gpu,
        "clocks": {"sm_mhz": 2100, "mem_mhz": 8000, "power_limit_w": 90},
        "bucket": bucket,
        "captures": captures,
        "packed_qkv": packed_qkv,
        "repeat": repeat,
    }
    if tag is not None:
        meta["tag"] = tag
    (folder / f"{run_id}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    path = folder / f"{run_id}.jsonl"
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps({**row, "run_id": run_id}) + "\n")
    return path


def two_prompt_rows(ms_total: float, passes: int, tokens: int) -> list[dict]:
    half_ms, half_passes, half_tokens = ms_total / 2, passes // 2, tokens // 2
    return [
        {
            "prompt_id": f"p{index}",
            "gen_tokens": half_tokens,
            "passes": half_passes,
            "ms_total": half_ms,
            "ms_per_pass": half_ms / half_passes,
            "tok_per_s": half_tokens * 1000 / half_ms,
        }
        for index in range(2)
    ]


def build_waterfall(folder: Path) -> None:
    write_run(
        folder,
        "reference-1",
        two_prompt_rows(200.0, 20, 20),
        tag="reference",
        repeat=1,
        bucket=None,
        captures=False,
    )
    write_run(
        folder,
        "reference-2",
        two_prompt_rows(180.0, 20, 20),
        tag="reference",
        repeat=2,
        bucket=None,
        captures=False,
    )
    write_run(
        folder,
        "reference-3",
        two_prompt_rows(220.0, 20, 20),
        tag="reference",
        repeat=3,
        bucket=None,
        captures=False,
    )
    write_run(folder, "stage1-1", two_prompt_rows(100.0, 20, 40), tag="stage1_graphs", repeat=1)
    write_run(folder, "stage1-2", two_prompt_rows(90.0, 20, 40), tag="stage1_graphs", repeat=2)
    write_run(folder, "stage1-3", two_prompt_rows(104.0, 20, 40), tag="stage1_graphs", repeat=3)


def test_summarize_waterfall_medians_and_spread(tmp_path: Path) -> None:
    folder = tmp_path / "wf"
    build_waterfall(folder)
    # An untagged run (e.g. a stray bench_op measurement) must be ignored.
    write_run(folder, "untagged", two_prompt_rows(10.0, 10, 10), tag=None)

    runs = load_waterfall_runs(folder)
    assert len(runs) == 6
    assert {run.tag for run in runs} == {"reference", "stage1_graphs"}

    summaries = summarize_waterfall(folder)
    assert [bar.tag for bar in summaries] == ["reference", "stage1_graphs"]
    assert [bar.label for bar in summaries] == ["Reference (HF)", "Stage-1 Graphs (stock)"]

    reference = summaries[0]
    assert reference.n == 3
    assert reference.median_ms_per_pass == pytest.approx(10.0)
    assert reference.min_ms_per_pass == pytest.approx(9.0)
    assert reference.max_ms_per_pass == pytest.approx(11.0)
    assert reference.median_tok_per_s == pytest.approx(100.0)
    assert reference.median_passes == pytest.approx(20.0)
    assert reference.captures is False
    assert reference.bucket is None
    assert reference.sm_mhz == 2100
    assert reference.mem_mhz == 8000
    assert len(reference.jsonl_paths) == 3

    stage1 = summaries[1]
    assert stage1.median_ms_per_pass == pytest.approx(5.0)
    assert stage1.min_ms_per_pass == pytest.approx(4.5)
    assert stage1.max_ms_per_pass == pytest.approx(5.2)
    assert stage1.median_tok_per_s == pytest.approx(400.0)
    assert stage1.median_passes == pytest.approx(20.0)
    assert stage1.captures is True
    assert stage1.bucket == 256


def test_summarize_waterfall_appends_unknown_tags(tmp_path: Path) -> None:
    folder = tmp_path / "wf-extra"
    build_waterfall(folder)
    write_run(folder, "custom-1", two_prompt_rows(50.0, 10, 10), tag="custom_bar", repeat=1)
    assert [bar.tag for bar in summarize_waterfall(folder)] == [
        "reference",
        "stage1_graphs",
        "custom_bar",
    ]


def test_print_waterfall_table_includes_every_column(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "wf-table"
    build_waterfall(folder)
    print_waterfall_table(summarize_waterfall(folder))
    output = capsys.readouterr().out
    for column in (
        "Stage",
        "Median ms/pass",
        "Spread (min–max)",
        "Median tok/s",
        "Passes",
        "Captures",
        "Bucket",
        "Clocks",
        "Result files",
    ):
        assert column in output
    assert "Reference (HF)" in output


def test_plot_waterfall_writes_png(tmp_path: Path) -> None:
    folder = tmp_path / "wf-plot"
    build_waterfall(folder)
    out = tmp_path / "waterfall.png"
    plot_waterfall(folder, out)
    assert out.exists()
    assert out.stat().st_size > 0


def write_attention_runs(folder: Path) -> None:
    implementations = ["ours+graph", "hf_cat+graph", "sdpa_nomask+graph"]
    for implementation in implementations:
        rows = []
        for m in (1, 32, 64):
            for index, length in enumerate(LENGTHS):
                scale = 1.0 if m == 1 else (1.2 if m == 32 else 1.5)
                rows.append(
                    {
                        "op": "block_attention",
                        "implementation": implementation,
                        "backend": "ours" if implementation.startswith("ours") else "torch",
                        "M": m,
                        "L": length,
                        "ms": 0.002 * (length / 128) * scale + 0.001 * index,
                    }
                )
        # Other ops in the same folder must be ignored by the sweep parser.
        rows.append({"op": "silu_mul", "implementation": implementation, "M": 32, "L": 256, "ms": 1.0})
        write_run(
            folder,
            f"attn-{implementation.replace('+', '_')}",
            rows,
            tag=None,
            bucket=None,
            captures=True,
        )


def test_attention_points_and_plot(tmp_path: Path) -> None:
    folder = tmp_path / "attn"
    write_attention_runs(folder)

    points, gpu = load_attention_points(folder)
    assert gpu == GPU
    assert set(points) == {
        (m, implementation)
        for m in (1, 32, 64)
        for implementation in ("ours+graph", "hf_cat+graph", "sdpa_nomask+graph")
    }
    ours_32 = points[(32, "ours+graph")]
    assert [length for length, _ in ours_32] == LENGTHS
    assert all(ms > 0 for _, ms in ours_32)

    out = tmp_path / "sweep.png"
    plot_attention_sweep(folder, out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_summarize_waterfall_handles_null_repeat_and_validates_slices(tmp_path: Path) -> None:
    folder = tmp_path / "wf-null"
    write_run(folder, "null-1", two_prompt_rows(100.0, 20, 40), tag="reference", repeat=None)  # type: ignore[arg-type]
    write_run(folder, "null-2", two_prompt_rows(120.0, 20, 40), tag="reference", repeat=None)  # type: ignore[arg-type]
    bars = summarize_waterfall(folder)
    assert bars[0].n == 2 and bars[0].median_ms_per_pass == pytest.approx(5.5)

    mismatch = tmp_path / "wf-bad"
    write_run(mismatch, "r1", two_prompt_rows(100.0, 20, 40), tag="stage1_graphs", repeat=1)
    write_run(mismatch, "r2", two_prompt_rows(100.0, 20, 40)[:1], tag="stage1_graphs", repeat=2)
    with pytest.raises(ValueError, match="prompt slice mismatch"):
        summarize_waterfall(mismatch)
