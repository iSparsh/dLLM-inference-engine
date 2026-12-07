"""CPU unit tests for G4 prose prompts, grid summary, llama.cpp parsers and plots."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from bench.bench_generate import build_prompt_ids, load_prompt_items
from bench.plot_final_waterfall import build_final_waterfall
from bench.plot_grid import build_grid_plot
from bench.plot_speed_accuracy import build_speed_accuracy_plot
from bench.run_grid import build_bench_cmd, format_markdown, summarize_grid
from bench.run_llamacpp import parse_llama_bench_json, parse_llama_cli_verbose
from dllm.prompts import prose_messages, prose_prompt_ids


class _FakeTokenizer:
    def apply_chat_template(
        self, messages: list[dict], add_generation_prompt: bool, return_tensors: str
    ) -> torch.Tensor:
        text = messages[0]["content"]
        tokens = [101 + (ord(ch) % 50) for ch in text[:12]]
        return torch.tensor([tokens], dtype=torch.long)


def test_prose_prompts_and_template(tmp_path: Path) -> None:
    path = Path("eval/prose_prompts.jsonl")
    items = load_prompt_items(path)
    assert len(items) == 10
    assert items[0]["id"] == "prose-0001"
    assert items[0]["prompt"] == "Give me a short introduction to large language models."
    assert len({item["id"] for item in items}) == 10

    msg = prose_messages(items[0]["prompt"])
    assert msg == [{"role": "user", "content": items[0]["prompt"]}]
    ids = prose_prompt_ids(_FakeTokenizer(), items[0]["prompt"], "cpu")
    assert ids.ndim == 1 and len(ids) == 12
    built = build_prompt_ids(_FakeTokenizer(), items[0], "prose", torch.device("cpu"))
    assert torch.equal(ids, built)


def test_run_grid_cmd_and_summarize(tmp_path: Path) -> None:
    cmd = build_bench_cmd(
        suite="prose",
        label="dllm_ours_tau0.9",
        model="dllm",
        engine="ours",
        tau=0.9,
        packed_qkv=True,
        p2=True,
        repeat=2,
        prompts=10,
        max_new_tokens=512,
        capacity=1024,
        out_dir="grid_test",
    )
    assert "--prompts-file" in cmd and "eval/prose_prompts.jsonl" in cmd
    assert "--prompt-kind" in cmd and "prose" in cmd
    assert "--p2" in cmd and "--packed-qkv" in cmd

    out_dir = tmp_path / "grid"
    out_dir.mkdir()
    for uid, rep, ms1, ms2, mtime in [
        ("run_1_old", 1, 9000.0, 9000.0, 900),
        ("run_1", 1, 1000.0, 2000.0, 1001),
        ("run_2", 2, 950.0, 2000.0, 1002),
    ]:
        (out_dir / f"{uid}.meta.json").write_text(
            json.dumps(
                {
                    "tag": "gsm8k__dllm_ours_tau0.9",
                    "suite": "gsm8k",
                    "repeat": rep,
                    "model": "dllm",
                    "engine": "ours",
                    "tau": 0.9,
                    "packed_qkv": True,
                    "p2": True,
                    "run_id": uid,
                }
            )
        )
        rows = [
            {"prompt_id": "p0", "gen_tokens": 100, "passes": 50, "ms_total": ms1, "p2_attempts": 5, "p2_hits": 4},
            {"prompt_id": "p1", "gen_tokens": 150, "passes": 70, "ms_total": ms2, "p2_attempts": 5, "p2_hits": 5},
        ]
        (out_dir / f"{uid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        os.utime(out_dir / f"{uid}.meta.json", (mtime, mtime))

    (out_dir / "ar_1.meta.json").write_text(
        json.dumps(
            {
                "tag": "gsm8k__ar_ours",
                "suite": "gsm8k",
                "repeat": 1,
                "model": "ar",
                "engine": "ours",
                "tau": None,
                "packed_qkv": True,
                "p2": False,
                "run_id": "ar_1",
            }
        )
    )
    (out_dir / "ar_1.jsonl").write_text(
        json.dumps({"gen_tokens": 120, "passes": 120, "ms_total": 1500.0}) + "\n"
    )

    sums = summarize_grid(out_dir)
    assert len(sums) == 2
    assert sums[0].tag == "gsm8k__dllm_ours_tau0.9"
    assert sums[0].repeats == 2
    assert sums[0].median_ms_total == 2975.0
    assert sums[0].p2_hits == 9 and sums[0].p2_attempts == 10
    assert abs(sums[0].p2_hit_rate - 0.9) < 1e-6
    md = format_markdown(sums)
    assert "dllm_ours_tau0.9" in md and "ar_ours" in md


def test_parse_llamacpp_outputs() -> None:
    bench_raw = json.dumps(
        [
            {
                "build_commit": "792fcf4",
                "gpu_info": "RTX 4060",
                "model_type": "qwen2 1.5B BF16",
                "model_filename": "m.gguf",
                "flash_attn": 1,
                "n_gpu_layers": 99,
                "n_prompt": 128,
                "n_gen": 0,
                "avg_ts": 5700.123,
                "stddev_ts": 12.34,
                "samples_ts": [5690.0, 5710.0],
            },
            {
                "build_commit": "792fcf4",
                "gpu_info": "RTX 4060",
                "model_type": "qwen2 1.5B BF16",
                "model_filename": "m.gguf",
                "flash_attn": 1,
                "n_gpu_layers": 99,
                "n_prompt": 0,
                "n_gen": 128,
                "avg_ts": 74.567,
                "stddev_ts": 0.45,
                "samples_ts": [74.1, 75.0],
            },
        ]
    )
    parsed = parse_llama_bench_json(bench_raw)
    assert parsed["pp128"]["avg_ts"] == 5700.12
    assert parsed["tg128"]["avg_ts"] == 74.57

    cli_raw = (
        '0.01.291 D srv: data: {"choices":[],"__verbose":{"stop_type":"eos","timings":'
        '{"prompt_n":40,"prompt_ms":50.0,"prompt_per_second":800.0,'
        '"predicted_n":100,"predicted_ms":1250.0,"predicted_per_second":79.2}}}\n'
        "[ Prompt: 800.0 t/s | Generation: 79.2 t/s ]\n"
    )
    cli_parsed = parse_llama_cli_verbose(cli_raw)
    assert cli_parsed["prompt_tokens"] == 40
    assert cli_parsed["gen_tokens"] == 100
    assert abs(cli_parsed["ms_total"] - 1300.0) < 1e-6
    assert abs(cli_parsed["tok_per_s"] - 76.92) < 1e-6
    assert cli_parsed["decode_tok_per_s"] == 79.2

    fallback = parse_llama_cli_verbose("[ Prompt: 650.4 t/s | Generation: 73.1 t/s ]")
    assert fallback["prompt_tok_per_s"] == 650.4
    assert fallback["decode_tok_per_s"] == 73.1


def test_g4_charts_render_cpu(tmp_path: Path) -> None:
    res_root = tmp_path / "results"
    (res_root / "waterfall").mkdir(parents=True)
    (res_root / "g3_p1_p2").mkdir(parents=True)
    (res_root / "grid_4060").mkdir(parents=True)
    (res_root / "llamacpp_4060").mkdir(parents=True)
    (res_root / "g4_gsm8k_4060").mkdir(parents=True)

    # Fake waterfall & p2 stages
    wf_tags = [
        ("waterfall", "reference", 16000.0),
        ("waterfall", "stage1_graphs", 15000.0),
        ("waterfall", "all_5_ops_packed_qkv", 13200.0),
        ("g3_p1_p2", "g3_tau09_p1_p2", 12500.0),
    ]
    for idx, (sub, tag, ms) in enumerate(wf_tags):
        (res_root / sub / f"w{idx}.meta.json").write_text(json.dumps({"tag": tag, "repeat": 1}))
        (res_root / sub / f"w{idx}.jsonl").write_text(
            json.dumps({"gen_tokens": 1850, "passes": 900, "ms_total": ms}) + "\n"
        )

    grid_summary = []
    for suite in ("gsm8k", "prose"):
        for tag, model, eng, tau, tps, tpp in [
            ("dllm_ref_tau0.9", "dllm", "reference", 0.9, 110.0, 1.9),
            ("dllm_ours_tau0.9", "dllm", "ours", 0.9, 150.0, 2.0),
            ("ar_ref", "ar", "reference", None, 48.0, 0.99),
            ("ar_ours", "ar", "ours", None, 72.0, 0.99),
        ]:
            grid_summary.append(
                {
                    "suite": suite,
                    "tag": f"{suite}__{tag}",
                    "model": model,
                    "engine": eng,
                    "tau": tau,
                    "median_tok_per_s": tps,
                    "min_tok_per_s": tps - 1.0,
                    "max_tok_per_s": tps + 1.0,
                    "tokens_per_pass": tpp,
                }
            )
    (res_root / "grid_4060" / "summary.json").write_text(json.dumps(grid_summary))
    (res_root / "llamacpp_4060" / "llama_cli_prompts.meta.json").write_text(
        json.dumps(
            {
                "suite_totals": {
                    "gsm8k": {"e2e_tok_per_s": 71.0, "decode_tok_per_s": 74.0},
                    "prose": {"e2e_tok_per_s": 72.0, "decode_tok_per_s": 74.5},
                }
            }
        )
    )

    wf_out = build_final_waterfall(res_root, tmp_path / "wf.png")
    grid_out = build_grid_plot(res_root / "grid_4060", res_root / "llamacpp_4060", tmp_path / "grid.png")
    assert wf_out.stat().st_size > 1000
    assert grid_out.stat().st_size > 1000

    # Fake gsm8k accuracy folder with 2 real-format rows per setting
    five_ops_map = {
        k: "ours"
        for k in ("example_axpy", "add_rmsnorm", "rope_kv_write", "block_attention", "silu_mul", "select_commit")
    }
    for uid, model, engine, tau, ops, packed, p2, ans, tps in [
        ("r1", "dllm", "reference", 0.9, {}, False, False, True, 115.0),
        ("r2", "dllm", "ours", 0.9, five_ops_map, True, True, True, 150.0),
        ("r3", "ar", "reference", None, {}, False, False, False, 48.0),
        ("r4", "ar", "ours", None, five_ops_map, True, False, True, 70.0),
    ]:
        (res_root / "g4_gsm8k_4060" / f"{uid}.meta.json").write_text(
            json.dumps(
                {
                    "run_id": uid,
                    "model": model,
                    "engine": engine,
                    "tau": tau,
                    "gpu": "RTX 4060",
                    "max_new_tokens": 512,
                    "ops": ops,
                    "packed_qkv": packed,
                    "p2": p2,
                }
            )
        )
        rows = [
            {"prompt_id": "gsm8k-0001", "correct": ans, "gen_tokens": int(tps), "passes": 50, "ms_total": 1000.0, "text": "#### 1"},
            {"prompt_id": "gsm8k-0002", "correct": True, "gen_tokens": int(tps), "passes": 50, "ms_total": 1000.0, "text": "#### 2"},
        ]
        (res_root / "g4_gsm8k_4060" / f"{uid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    sa_out = build_speed_accuracy_plot([res_root / "g4_gsm8k_4060"], res_root / "llamacpp_4060", tmp_path / "sa.png")
    assert sa_out.stat().st_size > 1000


def test_grid_and_waterfall_validation_and_p1p2p3_fixes(tmp_path: Path) -> None:
    import pytest
    from bench.plot_p1_p2_p3 import load_hit_rates, load_p1_p2_summaries
    from bench.plot_speed_accuracy import _collect_points

    bad_grid = tmp_path / "bad_grid"
    bad_grid.mkdir()
    for rep, nrows in [(1, 2), (2, 1)]:
        uid = f"g{rep}"
        (bad_grid / f"{uid}.meta.json").write_text(
            json.dumps({"tag": "gsm8k__ar_ours", "suite": "gsm8k", "repeat": rep, "model": "ar", "engine": "ours", "run_id": uid})
        )
        rows = [{"prompt_id": f"p{i}", "gen_tokens": 10, "passes": 10, "ms_total": 100.0} for i in range(nrows)]
        (bad_grid / f"{uid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="prompt slice mismatch"):
        summarize_grid(bad_grid)

    p1p2_dir = tmp_path / "p1p2"
    p1p2_dir.mkdir()
    for idx, ms in enumerate([1000.0, 3000.0]):
        (p1p2_dir / f"r{idx}.meta.json").write_text(json.dumps({"tag": "g3_tau09_p1", "gpu": "RTX 4060"}))
        (p1p2_dir / f"r{idx}.jsonl").write_text(
            json.dumps({"gen_tokens": 100, "passes": 50, "ms_total": ms}) + "\n"
        )
    s = load_p1_p2_summaries(p1p2_dir)[0]
    assert s.median_ms_total == pytest.approx(2000.0)

    empty_hr = tmp_path / "empty_hr"
    empty_hr.mkdir()
    with pytest.raises(ValueError, match="No hit-rate JSONL"):
        load_hit_rates(empty_hr)

    sa_dir = tmp_path / "sa_filter"
    sa_dir.mkdir()
    ops = {k: "ours" for k in ("add_rmsnorm", "rope_kv_write", "block_attention", "silu_mul", "select_commit")}
    for uid, model, packed, p2, early in [
        ("a", "ar", False, False, None),
        ("d", "dllm", True, True, False),
    ]:
        (sa_dir / f"{uid}.meta.json").write_text(
            json.dumps({"run_id": uid, "model": model, "engine": "ours", "tau": None if model == "ar" else 0.9, "gpu": "RTX 4060", "max_new_tokens": 512, "ops": ops, "packed_qkv": packed, "p2": p2, "early_stop": early})
        )
        (sa_dir / f"{uid}.jsonl").write_text(
            json.dumps({"prompt_id": "gsm8k-0001", "correct": True, "gen_tokens": 50, "passes": 50, "ms_total": 1000.0, "text": "#### 1"}) + "\n"
        )
    assert _collect_points([sa_dir]) == []

    real_cli_log = (
        'srv  eval_progress: prompt done\n'
        'data: {"content":"Final answer: 18"}\n'
        'data: {"choices":[],"__verbose":{"stop_type":"eos","timings":{"prompt_n":132,"prompt_ms":21.5,"prompt_per_second":6139.5,"predicted_n":214,"predicted_ms":2890.1,"predicted_per_second":73.7}}}\n'
        'data: [DONE]\n'
    )
    parsed = parse_llama_cli_verbose(real_cli_log)
    assert parsed["prompt_tokens"] == 132 and parsed["gen_tokens"] == 214 and parsed["stop_type"] == "eos"
