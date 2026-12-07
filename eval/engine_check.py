"""Check our engine's GSM8K answers against the reference decoder's (docs/specs/accuracy.md, Problem 6).

Pairs each run in the engine folder with the reference run of the same model and tau, and
compares every problem's generated token ids, stop token included. Grades include the hand
corrections in eval/hand_grades.jsonl.

Example: uv run python eval/engine_check.py results/gsm8k_engine results/gsm8k
"""

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import NamedTuple

from dllm.hand_grades import final_grade, load_hand_grades
from dllm.results import gpu_family


class Run(NamedTuple):
    meta: dict
    rows: dict[str, dict]

    @property
    def setting(self) -> str:
        return "AR" if self.meta["model"] == "ar" else f"τ = {self.meta['tau']}"

    @property
    def our_kernels(self) -> str:
        names = [name for name, backend in self.meta["ops"].items() if backend == "ours"]
        base = ", ".join(names) or "none"
        flags: list[str] = []
        if self.meta.get("packed_qkv"):
            flags.append("packed_qkv")
        if self.meta["model"] == "dllm":
            if self.meta.get("p2"):
                flags.append("p2")
            if self.meta.get("early_stop") is False:
                flags.append("no-p1")
        return f"{base} [{', '.join(flags)}]" if flags else base

    @property
    def seconds_per_problem(self) -> float:
        return mean(row["ms_total"] for row in self.rows.values()) / 1000

    @property
    def correct(self) -> int:
        return sum(row["correct"] for row in self.rows.values())


class Difference(NamedTuple):
    prompt_id: str
    first_different_token: int
    reference_correct: bool
    engine_correct: bool


def load_runs(results_folder: Path) -> list[Run]:
    hand_grades = load_hand_grades()
    runs = []
    for meta_path in sorted(results_folder.glob("*.meta.json")):
        meta = json.loads(meta_path.read_text())
        rows_path = meta_path.with_name(f"{meta['run_id']}.jsonl")
        if not rows_path.exists():
            raise ValueError(f"{meta_path} has no rows; delete it or rerun that job.")
        rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
        graded = {
            row["prompt_id"]: {**row, "correct": final_grade(row, hand_grades)}
            for row in rows
        }
        runs.append(Run(meta, graded))
    return runs


def is_plain_reference(run: Run) -> bool:
    commit_rules = (run.meta.get("stable_guess"), run.meta.get("look_ahead"))
    return run.meta["engine"] == "reference" and commit_rules == (None, None)


def reference_for(engine_run: Run, reference_runs: list[Run]) -> Run:
    matches = [
        run
        for run in reference_runs
        if is_plain_reference(run)
        and (run.meta["model"], run.meta["tau"])
        == (engine_run.meta["model"], engine_run.meta["tau"])
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one reference run for {engine_run.setting}; found {len(matches)}."
        )
    reference = matches[0]
    for setting in ("gpu", "max_new_tokens"):
        ref_val = reference.meta[setting]
        eng_val = engine_run.meta[setting]
        cmp_ref = gpu_family(ref_val) if setting == "gpu" else ref_val
        cmp_eng = gpu_family(eng_val) if setting == "gpu" else eng_val
        if cmp_ref != cmp_eng:
            raise ValueError(
                f"{engine_run.setting}: the engine ran with {setting} "
                f"{eng_val!r}, the reference with {ref_val!r}."
            )
    if set(reference.rows) != set(engine_run.rows):
        raise ValueError(f"{engine_run.setting}: the runs cover different problems.")
    return reference


def first_different_token(reference_ids: list[int], engine_ids: list[int]) -> int:
    pairs = zip(reference_ids, engine_ids)
    return next(
        (index for index, (left, right) in enumerate(pairs) if left != right),
        min(len(reference_ids), len(engine_ids)),
    )


def differences(reference: Run, engine_run: Run) -> list[Difference]:
    found = []
    for prompt_id, reference_row in reference.rows.items():
        engine_row = engine_run.rows[prompt_id]
        if reference_row["token_ids"] != engine_row["token_ids"]:
            found.append(
                Difference(
                    prompt_id,
                    first_different_token(reference_row["token_ids"], engine_row["token_ids"]),
                    reference_row["correct"],
                    engine_row["correct"],
                )
            )
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("engine_results", type=Path, help="folder of --engine ours runs")
    parser.add_argument("reference_results", type=Path, help="folder of reference runs")
    args = parser.parse_args()

    reference_runs = load_runs(args.reference_results)
    engine_runs = [
        run for run in load_runs(args.engine_results)
    ]
    non_ours = [run.meta.get("run_id") for run in engine_runs if run.meta.get("engine") != "ours"]
    if non_ours:
        raise ValueError(f"{args.engine_results} must contain only engine='ours' runs; found {non_ours}.")
    engine_runs = sorted(
        engine_runs,
        key=lambda run: (
            run.meta["model"] != "ar",
            -(run.meta.get("tau") or 0.0),
            bool(run.meta.get("packed_qkv")),
            bool(run.meta.get("p2")),
            run.meta.get("early_stop") is not False,
            run.our_kernels,
        ),
    )
    print(
        "| Setting | Our kernels | Identical token ids | Correct, reference → engine "
        "| Seconds per problem, reference → engine | Speedup |"
    )
    print("|---|---|---|---|---|---|")
    found_by_run = []
    for engine_run in engine_runs:
        reference = reference_for(engine_run, reference_runs)
        found = differences(reference, engine_run)
        found_by_run.append((engine_run, found))
        problems = len(engine_run.rows)
        print(
            f"| {engine_run.setting} | {engine_run.our_kernels} "
            f"| {problems - len(found)} of {problems} "
            f"| {reference.correct} → {engine_run.correct} "
            f"| {reference.seconds_per_problem:.2f} → {engine_run.seconds_per_problem:.2f} "
            f"| {reference.seconds_per_problem / engine_run.seconds_per_problem:.2f}× |"
        )
    for engine_run, found in found_by_run:
        if not found:
            continue
        print(f"\n{engine_run.setting}, our kernels: {engine_run.our_kernels}")
        print("| Problem | First different token | Reference correct | Engine correct |")
        print("|---|---|---|---|")
        for difference in found:
            print(
                f"| {difference.prompt_id} | {difference.first_different_token} "
                f"| {difference.reference_correct} | {difference.engine_correct} |"
            )


if __name__ == "__main__":
    main()
