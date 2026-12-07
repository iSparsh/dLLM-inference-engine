import sys
from pathlib import Path

import pytest

from eval.gsm8k import extract_answer, is_correct, main, prefill_passes, select_problems


@pytest.mark.parametrize(
    ("generated_text", "expected"),
    [
        ("4 * 16 = 64\n#### 64", "64"),
        ("#### 57,500", "57500"),
        ("#### $1,234.50", "1234.50"),
        ("#### -7", "-7"),
        ("#### -$7", "-7"),
        ("#### 0.25", "0.25"),
        ("#### 18.", "18"),
        ("#### 18 dollars, not 20", "18"),
        ("#### The answer is 12.", "12"),
        ("3 + 4 = 7, so she has 7 apples.", "7"),
        ("He pays 20-8=12 dollars", "12"),
        ("Final answer: 15####", None),
        ("#### no number here", None),
        ("I cannot solve this.", None),
    ],
)
def test_extract_answer(generated_text: str, expected: str | None) -> None:
    assert extract_answer(generated_text) == expected


def test_subtraction_is_not_a_negative_number() -> None:
    assert extract_answer("That leaves 20-8") == "8"


@pytest.mark.parametrize(
    ("predicted", "gold", "expected"),
    [
        ("64", "64", True),
        ("64.00", "64", True),
        ("-7", "-7", True),
        ("65", "64", False),
        (None, "64", False),
    ],
)
def test_is_correct(predicted: str | None, gold: str, expected: bool) -> None:
    assert is_correct(predicted, gold) is expected


@pytest.mark.parametrize(
    ("arguments", "err_substr"),
    [
        (["--limit", "0"], "--limit"),
        (["--model", "ar", "--stable-guess", "0.8"], "--stable-guess"),
        (["--model", "dllm", "--max-new-tokens", "16"], "--max-new-tokens"),
        (["--model", "ar", "--max-new-tokens", "0"], "--max-new-tokens"),
        (["--ours", "silu_mul"], "--ours"),
        (["--engine", "ours", "--look-ahead", "0.9"], "--look-ahead"),
        (["--engine", "ours", "--ours", "no_such_op"], "--ours"),
        (["--engine", "reference", "--no-p1"], "--no-p1"),
        (["--engine", "reference", "--p2"], "--p2"),
        (["--engine", "reference", "--packed-qkv"], "--packed-qkv"),
        (["--engine", "reference", "--bucket", "256"], "--bucket"),
    ],
)
def test_main_rejects_settings_that_cannot_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    err_substr: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["gsm8k.py", *arguments])

    with pytest.raises(SystemExit):
        main()
    assert err_substr in capsys.readouterr().err


def test_prefill_passes_and_tie_check_model_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from eval import tie_check

    assert prefill_passes("ar", 10) == 1
    assert prefill_passes("dllm", 32) == 0
    assert prefill_passes("dllm", 33) == 1

    eng = tmp_path / "e.jsonl"
    ref = tmp_path / "r.jsonl"
    eng.write_text('{"prompt_id":"a","token_ids":[1]}\n')
    ref.write_text('{"prompt_id":"a","token_ids":[2]}\n')
    eng.with_suffix(".meta.json").write_text(json.dumps({"model": "dllm"}))
    monkeypatch.setattr(sys, "argv", ["tie_check.py", str(eng), str(ref)])
    with pytest.raises(ValueError, match="only supports model='ar'"):
        tie_check.main()


def test_select_problems_determinism_and_validation() -> None:
    items = [{"id": f"gsm8k-{i:04d}"} for i in range(100)]
    s1 = select_problems(items, seed=42, n=25)
    s2 = select_problems(items, seed=42, n=25)
    s3 = select_problems(items, seed=99, n=25)
    assert s1 == s2
    assert len(s1) == 25
    assert s1 != s3
    # Sorted order from original problem list is preserved.
    indices = [int(x["id"].split("-")[1]) for x in s1]
    assert indices == sorted(indices)

    with pytest.raises(ValueError, match="--limit"):
        select_problems(items, limit=10, seed=42, n=10)
    with pytest.raises(ValueError, match="together"):
        select_problems(items, seed=42)
    with pytest.raises(ValueError, match="between 1 and 100"):
        select_problems(items, seed=42, n=101)
