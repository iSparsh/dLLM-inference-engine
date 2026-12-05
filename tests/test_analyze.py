import json
from pathlib import Path

import pytest

from eval.analyze import (
    PairedCounts,
    Run,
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
