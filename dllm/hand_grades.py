"""Grades we corrected by hand after reading the saved answers (docs/report/accuracy.md).

eval/hand_grades.jsonl names each corrected answer by its problem and the SHA-256 of its
text, so an answer keeps its hand grade in every run that produced the same text.
"""

import hashlib
import json
from pathlib import Path

HAND_GRADES = Path(__file__).resolve().parents[1] / "eval/hand_grades.jsonl"


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def load_hand_grades(path: Path = HAND_GRADES) -> dict[tuple[str, str], bool]:
    grades: dict[tuple[str, str], bool] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        key = (entry["prompt_id"], entry["text_sha256"])
        val = bool(entry["correct"])
        if key in grades and grades[key] != val:
            raise ValueError(f"Conflicting hand grades for {key}")
        grades[key] = val
    return grades


def final_grade(row: dict, hand_grades: dict[tuple[str, str], bool]) -> bool:
    """The hand grade where we corrected this answer, otherwise the automatic grade."""
    return hand_grades.get((row["prompt_id"], text_sha256(row["text"])), row["correct"])
