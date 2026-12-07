import json
from pathlib import Path

import pytest

from dllm.hand_grades import HAND_GRADES, final_grade, load_hand_grades, text_sha256

RESULTS_FOLDERS = tuple(sorted(p for p in Path("results").rglob("*gsm8k*") if p.is_dir()))


def saved_rows() -> list[dict]:
    return [
        json.loads(line)
        for folder in RESULTS_FOLDERS
        for rows_path in folder.rglob("*.jsonl")
        for line in rows_path.read_text().splitlines()
        if line.strip()
    ]


def test_final_grade_uses_the_hand_grade_only_for_the_corrected_text() -> None:
    text = "Therefore, Adam will be 38 years old in 8 years."
    hand_grades = {("gsm8k-0909", text_sha256(text)): True}
    corrected = {"prompt_id": "gsm8k-0909", "text": text, "correct": False}
    other_answer = {**corrected, "text": "Adam will be 30."}

    assert final_grade(corrected, hand_grades) is True
    assert final_grade(other_answer, hand_grades) is False


def test_hand_grades_path_cwd_independent_and_rejects_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert HAND_GRADES.is_absolute()
    monkeypatch.chdir(tmp_path)
    assert load_hand_grades()

    path = tmp_path / "grades.jsonl"
    row1 = {"prompt_id": "p1", "text_sha256": "abc", "correct": True}
    row2 = {"prompt_id": "p1", "text_sha256": "abc", "correct": False}
    path.write_text("\n" + json.dumps(row1) + "\n\n")
    assert load_hand_grades(path) == {("p1", "abc"): True}
    path.write_text(json.dumps(row1) + "\n" + json.dumps(row2) + "\n")
    with pytest.raises(ValueError, match="Conflicting hand grades"):
        load_hand_grades(path)


def test_every_hand_grade_overturns_a_saved_automatic_grade() -> None:
    automatic = {
        (row["prompt_id"], text_sha256(row["text"])): row["correct"]
        for row in saved_rows()
    }

    for answer, correct in load_hand_grades().items():
        assert answer in automatic, f"{answer[0]}: no saved answer has this text"
        assert automatic[answer] != correct, f"{answer[0]}: agrees with the grader"
