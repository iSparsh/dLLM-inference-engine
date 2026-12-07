import json
from pathlib import Path

import pytest

from eval.analyze import (
    PairedCounts,
    Run,
    compare_engine,
    comparisons,
    load_runs,
    mcnemar_p_value,
    paired_counts,
    wilson_interval,
)


def run_with(
    correct_by_problem: dict[str, bool],
    model: str = "dllm",
    tau: float | None = 0.9,
    commit_rule: str | None = None,
) -> Run:
    rows = {
        prompt_id: {"correct": correct}
        for prompt_id, correct in correct_by_problem.items()
    }
    return Run(
        model=model,
        tau=tau,
        commit_rule=commit_rule,
        gpu="any",
        engine="reference",
        max_new_tokens=512,
        rows=rows,
    )


def write_meta(folder: Path, run_id: str, **settings: object) -> None:
    meta = {
        "run_id": run_id,
        "model": "dllm",
        "tau": 0.9,
        "gpu": "any",
        "engine": "reference",
        "max_new_tokens": 512,
        **settings,
    }
    (folder / f"{run_id}.meta.json").write_text(json.dumps(meta))


def write_run(folder: Path, run_id: str, **settings: object) -> None:
    write_meta(folder, run_id, **settings)
    row = {"prompt_id": "gsm8k-0001", "correct": True, "text": "#### 4"}
    (folder / f"{run_id}.jsonl").write_text(json.dumps(row) + "\n")


def test_wilson_interval_matches_the_textbook_value() -> None:
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-4)
    assert high == pytest.approx(0.5962, abs=1e-4)


def test_wilson_interval_stays_inside_zero_and_one() -> None:
    low, high = wilson_interval(0, 100)
    assert low == pytest.approx(0)
    assert 0 < high < 0.05


@pytest.mark.parametrize(
    ("only_first_right", "only_second_right", "expected"),
    [
        (1, 9, 22 / 1024),
        (9, 1, 22 / 1024),
        (5, 5, 1.0),
        (0, 0, 1.0),
        (0, 6, 2 / 64),
    ],
)
def test_mcnemar_p_value(
    only_first_right: int, only_second_right: int, expected: float
) -> None:
    assert mcnemar_p_value(only_first_right, only_second_right) == pytest.approx(
        expected
    )


def test_paired_counts() -> None:
    setting = run_with({"a": True, "b": True, "c": False, "d": False, "e": True})
    baseline = run_with({"a": True, "b": False, "c": True, "d": False, "e": False})

    assert paired_counts(setting, baseline) == PairedCounts(
        both_right=1, only_setting_right=2, only_baseline_right=1, both_wrong=1
    )


def test_comparisons_wait_for_their_baseline() -> None:
    autoregressive = run_with({"a": True}, model="ar", tau=None)
    plain = run_with({"a": True}, tau=0.9)
    rule_without_plain_run = run_with({"a": True}, tau=0.8, commit_rule="stable guess")

    pairs = comparisons([autoregressive, plain, rule_without_plain_run])

    assert pairs == [(plain, autoregressive)]


def test_load_runs_rejects_mixed_token_budgets(tmp_path: Path) -> None:
    write_run(tmp_path, "full", tau=0.9)
    write_run(tmp_path, "short", tau=0.8, max_new_tokens=256)

    with pytest.raises(ValueError, match="same max_new_tokens"):
        load_runs(tmp_path)


def test_load_runs_names_a_run_without_rows(tmp_path: Path) -> None:
    write_meta(tmp_path, "died-in-warm-up")

    with pytest.raises(ValueError, match="died-in-warm-up.meta.json has no rows"):
        load_runs(tmp_path)


def test_load_runs_rejects_an_empty_folder(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No runs"):
        load_runs(tmp_path)


def write_engine_run(
    folder: Path, run_id: str, engine: str, rows: list[dict], **settings: object
) -> Path:
    write_meta(folder, run_id, engine=engine, **settings)
    (folder / f"{run_id}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return folder / f"{run_id}.meta.json"


def graded_row(prompt_id: str, token_ids: list[int], correct: bool) -> dict:
    return {
        "prompt_id": prompt_id,
        "token_ids": token_ids,
        "correct": correct,
        "text": f"{prompt_id} {token_ids}",
    }


def test_compare_engine_reports_exact_matches_and_accuracy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [graded_row("a", [1, 2], True), graded_row("b", [3], False)]
    reference = write_engine_run(tmp_path, "ref", "reference", rows)
    engine = write_engine_run(tmp_path, "ours", "ours", rows)

    compare_engine(reference, engine)

    output = capsys.readouterr().out
    assert "Exact token matches including EOS: 2/2" in output
    assert "Accuracy: reference 1/2, engine 1/2" in output
    assert "Both right 1, engine only 0, reference only 0, both wrong 1" in output
    assert "McNemar p = 1.000" in output
    assert "Different token sequences" not in output


def test_compare_engine_lists_diverging_problems_and_pairs_grades(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reference = write_engine_run(
        tmp_path,
        "ref",
        "reference",
        [graded_row("a", [1], True), graded_row("b", [2], False), graded_row("c", [3], True)],
    )
    engine = write_engine_run(
        tmp_path,
        "ours",
        "ours",
        [graded_row("a", [1], True), graded_row("b", [9], True), graded_row("c", [8], True)],
    )

    compare_engine(reference, engine)

    output = capsys.readouterr().out
    assert "Exact token matches including EOS: 1/3" in output
    assert "Accuracy: reference 2/3, engine 3/3" in output
    assert "Both right 2, engine only 1, reference only 0, both wrong 0" in output
    assert "McNemar p = 1.000" in output
    assert "Different token sequences: b, c" in output


def test_compare_engine_rejects_runs_in_the_wrong_order(tmp_path: Path) -> None:
    rows = [graded_row("a", [1], True)]
    reference = write_engine_run(tmp_path, "ref", "reference", rows)
    engine = write_engine_run(tmp_path, "ours", "ours", rows)

    with pytest.raises(ValueError, match="reference run first"):
        compare_engine(engine, reference)


@pytest.mark.parametrize(
    ("engine_rows", "engine_settings"),
    [
        ([graded_row("a", [1], True)], {"tau": 0.8}),
        ([graded_row("a", [1], True)], {"max_new_tokens": 256}),
        ([graded_row("z", [1], True)], {}),
    ],
)
def test_compare_engine_rejects_mismatched_runs(
    tmp_path: Path, engine_rows: list[dict], engine_settings: dict
) -> None:
    reference = write_engine_run(tmp_path, "ref", "reference", [graded_row("a", [1], True)])
    engine = write_engine_run(tmp_path, "ours", "ours", engine_rows, **engine_settings)

    with pytest.raises(ValueError, match="same model, decoding settings and problem IDs"):
        compare_engine(reference, engine)


def test_compare_engine_rejects_mismatched_gpu(tmp_path: Path) -> None:
    rows = [graded_row("a", [1], True)]
    reference = write_engine_run(tmp_path, "ref", "reference", rows, gpu="GPU A")
    engine = write_engine_run(tmp_path, "ours", "ours", rows, gpu="GPU B")

    with pytest.raises(ValueError, match="different GPUs"):
        compare_engine(reference, engine)


def test_gpu_family_accepts_both_euler_rtx4000_ada_variants(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [graded_row("a", [1, 2], True)]
    ref_dir = tmp_path / "mixed"
    ref_dir.mkdir()
    write_engine_run(ref_dir, "r1", "reference", rows, gpu="NVIDIA RTX 4000 SFF Ada", tau=0.9)
    write_engine_run(ref_dir, "r2", "reference", rows, gpu="NVIDIA RTX 4000 Ada Generation", tau=0.8)
    runs = load_runs(ref_dir)
    assert len(runs) == 2

    ref = write_engine_run(tmp_path, "ref", "reference", rows, gpu="NVIDIA RTX 4000 SFF Ada")
    eng = write_engine_run(tmp_path, "ours", "ours", rows, gpu="NVIDIA RTX 4000 Ada Generation")
    compare_engine(ref, eng)
    out = capsys.readouterr().out
    assert "Exact token matches including EOS: 1/1" in out


def test_analyze_main_skips_empty_commit_rule_chart_and_creates_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys
    from eval import analyze

    res_dir = tmp_path / "runs"
    res_dir.mkdir()
    for uid, tau, tokens in [("r1", 1.0, 20), ("r2", 0.9, 40)]:
        write_meta(res_dir, uid, tau=tau)
        (res_dir / f"{uid}.jsonl").write_text(
            json.dumps(
                {
                    "prompt_id": "gsm8k-0001",
                    "correct": True,
                    "text": "#### 4",
                    "gen_tokens": tokens,
                    "passes": 20,
                    "ms_total": 500.0,
                }
            )
            + "\n"
        )
    charts_dir = tmp_path / "nested" / "charts"
    monkeypatch.setattr(sys, "argv", ["analyze.py", str(res_dir), "--charts", str(charts_dir)])
    analyze.main()
    out = capsys.readouterr().out
    assert (charts_dir / "speed-vs-accuracy.png").exists()
    assert not (charts_dir / "commit-rules.png").exists()
    assert "Skipping commit-rules chart" in out


def test_engine_check_includes_options_and_rejects_reference(tmp_path: Path) -> None:
    import sys
    from eval import engine_check

    ref_dir, eng_dir = tmp_path / "ref", tmp_path / "eng"
    ref_dir.mkdir()
    eng_dir.mkdir()
    write_meta(ref_dir, "ref", ops={})
    (ref_dir / "ref.jsonl").write_text(
        json.dumps({"prompt_id": "a", "token_ids": [1], "correct": True, "text": "x", "ms_total": 100.0}) + "\n"
    )
    write_meta(eng_dir, "eng", engine="reference", ops={})
    (eng_dir / "eng.jsonl").write_text(
        json.dumps({"prompt_id": "a", "token_ids": [1], "correct": True, "text": "x", "ms_total": 100.0}) + "\n"
    )
    old_argv = sys.argv
    sys.argv = ["engine_check.py", str(eng_dir), str(ref_dir)]
    try:
        with pytest.raises(ValueError, match="only engine='ours'"):
            engine_check.main()
    finally:
        sys.argv = old_argv

    run = engine_check.Run(
        {"model": "dllm", "tau": 0.9, "ops": {"select_commit": "ours"}, "packed_qkv": True, "p2": True},
        {},
    )
    assert "packed_qkv" in run.our_kernels and "p2" in run.our_kernels
