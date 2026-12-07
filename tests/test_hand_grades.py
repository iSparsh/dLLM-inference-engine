import json
from pathlib import Path

from dllm.hand_grades import final_grade, load_hand_grades, text_sha256

RESULTS_FOLDERS = (Path("results/gsm8k"), Path("results/gsm8k_engine"))


def saved_rows() -> list[dict]:
    return [
        json.loads(line)
        for folder in RESULTS_FOLDERS
        for rows_path in folder.glob("*.jsonl")
        for line in rows_path.read_text().splitlines()
    ]


def test_final_grade_uses_the_hand_grade_only_for_the_corrected_text() -> None:
    text = "Therefore, Adam will be 38 years old in 8 years."
    hand_grades = {("gsm8k-0909", text_sha256(text)): True}
    corrected = {"prompt_id": "gsm8k-0909", "text": text, "correct": False}
    other_answer = {**corrected, "text": "Adam will be 30."}

    assert final_grade(corrected, hand_grades) is True
    assert final_grade(other_answer, hand_grades) is False


def test_every_hand_grade_overturns_a_saved_automatic_grade() -> None:
    automatic = {
        (row["prompt_id"], text_sha256(row["text"])): row["correct"]
        for row in saved_rows()
    }

    for answer, correct in load_hand_grades().items():
        assert answer in automatic, f"{answer[0]}: no saved answer has this text"
        assert automatic[answer] != correct, f"{answer[0]}: agrees with the grader"
