"""Summarize the GSM8K runs: accuracy, paired comparisons and the speed-vs-accuracy charts.

Reads every run eval/gsm8k.py wrote to one results folder, applies the hand-corrected grades
in eval/hand_grades.jsonl, and prints Markdown tables (docs/specs/accuracy.md, Problems 3 and 5).

Example: uv run python eval/analyze.py results/gsm8k
Engine agreement: uv run python eval/analyze.py --compare-engine REF.meta.json ENGINE.meta.json
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from math import comb, sqrt
from pathlib import Path
from statistics import mean
from typing import NamedTuple

import matplotlib.pyplot as plt

from dllm.hand_grades import final_grade, load_hand_grades
from dllm.results import gpu_family

Z_FOR_95_PERCENT = 1.959964
ONE_TOKEN_PER_PASS_TAU = 1.0
SETTINGS_EVERY_RUN_SHARES = ("gpu", "engine", "max_new_tokens")

AR_COLOR, DLLM_COLOR, COMMIT_RULE_COLOR = "#f47230", "#257de0", "#00b894"
TEXT_COLOR, MUTED_COLOR, GRID_COLOR = "#191919", "#9c9c9c", "#e3e3e3"
BELOW_POINT = ((0, -16), "center")
THRESHOLD_LABEL_PLACEMENT = {
    0.95: ((8, -14), "center"),
    0.8: ((-6, 9), "center"),
    0.7: ((-10, 0), "right"),
}
CONTEXT_THRESHOLD_LABEL_PLACEMENT = {
    0.8: ((-8, 12), "right"),
    0.7: ((-10, 0), "right"),
}
RULE_LABEL_PLACEMENT = {
    "stable guess > 0.5": ((10, -4), "left"),
    "stable guess > 0.8": ((10, 4), "left"),
    "look-ahead > 0.98": ((10, 4), "left"),
    "look-ahead > 0.9": ((-14, 2), "right"),
}


@dataclass(frozen=True)
class Run:
    model: str
    tau: float | None
    commit_rule: str | None
    gpu: str
    engine: str
    max_new_tokens: int
    rows: dict[str, dict]

    @property
    def label(self) -> str:
        if self.model == "ar":
            return "AR"
        threshold = f"τ = {self.tau}"
        return f"{threshold}, {self.commit_rule}" if self.commit_rule else threshold

    @property
    def correct(self) -> int:
        return sum(row["correct"] for row in self.rows.values())

    @property
    def accuracy(self) -> float:
        return self.correct / len(self.rows)

    @property
    def tokens_per_pass(self) -> float:
        rows = self.rows.values()
        return sum(row["gen_tokens"] for row in rows) / sum(
            row["passes"] for row in rows
        )

    @property
    def passes_per_problem(self) -> float:
        return mean(row["passes"] for row in self.rows.values())

    @property
    def seconds_per_problem(self) -> float:
        return mean(row["ms_total"] for row in self.rows.values()) / 1000


class PairedCounts(NamedTuple):
    both_right: int
    only_setting_right: int
    only_baseline_right: int
    both_wrong: int


def commit_rule_label(meta: dict) -> str | None:
    if meta.get("stable_guess") is not None:
        return f"stable guess > {meta['stable_guess']}"
    if meta.get("look_ahead") is not None:
        return f"look-ahead > {meta['look_ahead']}"
    return None


def load_run(meta_path: Path, hand_grades: dict[tuple[str, str], bool]) -> Run:
    meta = json.loads(meta_path.read_text())
    rows_path = meta_path.with_name(f"{meta['run_id']}.jsonl")
    if not rows_path.exists():
        raise ValueError(f"{meta_path} has no rows; delete it or rerun that job.")
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    return Run(
        model=meta["model"],
        tau=meta["tau"],
        commit_rule=commit_rule_label(meta),
        gpu=meta["gpu"],
        engine=meta["engine"],
        max_new_tokens=meta["max_new_tokens"],
        rows={
            row["prompt_id"]: {**row, "correct": final_grade(row, hand_grades)}
            for row in rows
        },
    )


def load_runs(results_folder: Path) -> list[Run]:
    """One run per setting, graded by hand where we corrected the automatic grade.

    Sorted as AR, then the dLLM by falling tau, then the commit rules.
    """
    hand_grades = load_hand_grades()
    meta_paths = sorted(results_folder.glob("*.meta.json"))
    runs = [load_run(path, hand_grades) for path in meta_paths]
    if not runs:
        raise ValueError(f"No runs in {results_folder}.")
    for setting in SETTINGS_EVERY_RUN_SHARES:
        raw_values = {run.label: getattr(run, setting) for run in runs}
        compared = {
            label: (gpu_family(val) if setting == "gpu" else val)
            for label, val in raw_values.items()
        }
        if len(set(compared.values())) > 1:
            raise ValueError(f"Every run needs the same {setting}; found {raw_values}.")
    repeated = [
        label
        for label, count in Counter(run.label for run in runs).items()
        if count > 1
    ]
    if repeated:
        raise ValueError(f"More than one run for {repeated}; keep one per setting.")
    if len({frozenset(run.rows) for run in runs}) > 1:
        raise ValueError("The runs cover different problems, so they cannot be paired.")
    return sorted(
        runs,
        key=lambda run: (run.model != "ar", run.commit_rule or "", -(run.tau or 0)),
    )


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    z = Z_FOR_95_PERCENT
    proportion = successes / trials
    denominator = 1 + z**2 / trials
    center = (proportion + z**2 / (2 * trials)) / denominator
    half_width = (
        z
        * sqrt(proportion * (1 - proportion) / trials + z**2 / (4 * trials**2))
        / denominator
    )
    return center - half_width, center + half_width


def mcnemar_p_value(only_first_right: int, only_second_right: int) -> float:
    """Exact two-sided binomial test on the problems where the two settings disagree."""
    disagreements = only_first_right + only_second_right
    smaller_side = min(only_first_right, only_second_right)
    tail = sum(comb(disagreements, k) for k in range(smaller_side + 1))
    return min(1.0, 2 * tail / 2**disagreements)


def paired_counts(setting: Run, baseline: Run) -> PairedCounts:
    outcomes = Counter(
        (row["correct"], baseline.rows[prompt_id]["correct"])
        for prompt_id, row in setting.rows.items()
    )
    return PairedCounts(
        outcomes[True, True],
        outcomes[True, False],
        outcomes[False, True],
        outcomes[False, False],
    )


def comparisons(runs: list[Run]) -> list[tuple[Run, Run]]:
    """Each dLLM setting against AR and tau = 1.0; each commit rule against its plain tau.

    A comparison is left out until its baseline has been run.
    """
    autoregressive = next((run for run in runs if run.model == "ar"), None)
    plain_by_tau = {
        run.tau: run for run in runs if run.model == "dllm" and not run.commit_rule
    }
    wanted = []
    for run in runs:
        if run.commit_rule:
            wanted.append((run, plain_by_tau.get(run.tau)))
        elif run.model == "dllm":
            wanted.append((run, autoregressive))
            if run.tau != ONE_TOKEN_PER_PASS_TAU:
                wanted.append((run, plain_by_tau.get(ONE_TOKEN_PER_PASS_TAU)))
    return [(run, baseline) for run, baseline in wanted if baseline is not None]


def format_p_value(p_value: float) -> str:
    return f"{p_value:.3f}" if p_value >= 0.001 else "< 0.001"


def print_settings_table(runs: list[Run]) -> None:
    print(
        "| Setting | Correct | Accuracy (95% interval) | Tokens per pass "
        "| Passes per problem | Seconds per problem |"
    )
    print("|---|---|---|---|---|---|")
    for run in runs:
        low, high = wilson_interval(run.correct, len(run.rows))
        print(
            f"| {run.label} | {run.correct} of {len(run.rows)} "
            f"| {run.accuracy:.0%} ({low:.0%}–{high:.0%}) | {run.tokens_per_pass:.2f} "
            f"| {run.passes_per_problem:.0f} | {run.seconds_per_problem:.2f} |"
        )


def print_paired_table(runs: list[Run]) -> None:
    print(
        "\n| Setting | Baseline | Both right | Only setting right "
        "| Only baseline right | Both wrong | McNemar p |"
    )
    print("|---|---|---|---|---|---|---|")
    for setting, baseline in comparisons(runs):
        counts = paired_counts(setting, baseline)
        p_value = mcnemar_p_value(counts.only_setting_right, counts.only_baseline_right)
        print(
            f"| {setting.label} | {baseline.label} | {counts.both_right} "
            f"| {counts.only_setting_right} | {counts.only_baseline_right} "
            f"| {counts.both_wrong} | {format_p_value(p_value)} |"
        )


def plot_points(
    axes: plt.Axes, runs: list[Run], color: str, marker: str, name: str
) -> None:
    axes.scatter(
        [run.seconds_per_problem for run in runs],
        [100 * run.accuracy for run in runs],
        s=64,
        color=color,
        marker=marker,
        edgecolor="white",
        linewidth=1.5,
        zorder=3,
        label=name,
    )


def plot_threshold_line(axes: plt.Axes, runs: list[Run], color: str, name: str) -> None:
    axes.plot(
        [run.seconds_per_problem for run in runs],
        [100 * run.accuracy for run in runs],
        color=color,
        linewidth=2,
        marker="o",
        markersize=8,
        markeredgecolor="white",
        markeredgewidth=1.5,
        zorder=2,
        label=name,
    )


def label_point(
    axes: plt.Axes, run: Run, text: str, offset: tuple[int, int], align: str = "center"
) -> None:
    axes.annotate(
        text,
        (run.seconds_per_problem, 100 * run.accuracy),
        xytext=offset,
        textcoords="offset points",
        ha=align,
        va="center",
        color=TEXT_COLOR,
        fontsize=9,
    )


def short_gpu_name(gpu: str) -> str:
    return gpu.removeprefix("NVIDIA ").removesuffix(" Generation")


def style_axes(axes: plt.Axes, title: str, gpu: str) -> None:
    axes.set_title(title, loc="left", fontsize=11, color=TEXT_COLOR)
    axes.set_xlabel(f"Time per problem on {short_gpu_name(gpu)} (s)")
    axes.set_ylabel("Accuracy (%)")
    axes.grid(color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, loc="lower right")


def plain_threshold_runs(runs: list[Run]) -> list[Run]:
    return [run for run in runs if run.model == "dllm" and not run.commit_rule]


def draw_threshold_chart(runs: list[Run], chart_path: Path) -> None:
    """The dLLM at each threshold against AR."""
    plain = plain_threshold_runs(runs)
    autoregressive = [run for run in runs if run.model == "ar"]
    figure, axes = plt.subplots(figsize=(7, 4.5))
    plot_threshold_line(axes, plain, DLLM_COLOR, "dLLM")
    plot_points(axes, autoregressive, AR_COLOR, "s", "AR")
    for run in plain:
        offset, align = THRESHOLD_LABEL_PLACEMENT.get(run.tau, BELOW_POINT)
        label_point(axes, run, f"τ = {run.tau}", offset, align)
    for run in autoregressive:
        label_point(axes, run, "AR", *BELOW_POINT)
    axes.margins(x=0.08, y=0.15)
    style_axes(axes, "Accuracy vs. time per problem", runs[0].gpu)
    figure.tight_layout()
    figure.savefig(chart_path, dpi=200)


def draw_commit_rule_chart(runs: list[Run], chart_path: Path) -> bool:
    """Each commit rule against the plain-threshold curve. Return False when skipped."""
    plain = plain_threshold_runs(runs)
    with_rule = [run for run in runs if run.commit_rule]
    if not with_rule:
        return False
    figure, axes = plt.subplots(figsize=(7, 5.5))
    plot_threshold_line(axes, plain, MUTED_COLOR, "dLLM, plain threshold")
    plot_points(axes, with_rule, COMMIT_RULE_COLOR, "^", "dLLM, τ = 0.9 + commit rule")
    for run in plain:
        offset, align = CONTEXT_THRESHOLD_LABEL_PLACEMENT.get(run.tau, BELOW_POINT)
        label_point(axes, run, f"τ = {run.tau}", offset, align)
    for run in with_rule:
        offset, align = RULE_LABEL_PLACEMENT.get(run.commit_rule, ((10, 0), "left"))
        label_point(axes, run, run.commit_rule, offset, align)
    rule_times = [run.seconds_per_problem for run in with_rule]
    axes.set_xlim(min(rule_times) - 0.2, max(rule_times) + 0.4)
    axes.margins(y=0.15)
    style_axes(axes, "Commit rules vs. lowering τ", runs[0].gpu)
    figure.tight_layout()
    figure.savefig(chart_path, dpi=200)
    return True


def compare_engine(reference_path: Path, engine_path: Path) -> None:
    """Print token-for-token agreement and paired grades of an engine run against the reference."""
    hand_grades = load_hand_grades()
    reference = load_run(reference_path, hand_grades)
    engine = load_run(engine_path, hand_grades)
    reference_meta = json.loads(reference_path.read_text())
    engine_meta = json.loads(engine_path.read_text())
    if reference_meta["engine"] != "reference" or engine_meta["engine"] != "ours":
        raise ValueError("Pass the reference run first and the engine run second.")
    if gpu_family(reference.gpu) != gpu_family(engine.gpu):
        raise ValueError(f"Runs used different GPUs: {reference.gpu!r} vs {engine.gpu!r}.")
    if (
        reference.model != engine.model
        or reference.tau != engine.tau
        or reference.commit_rule != engine.commit_rule
        or reference.max_new_tokens != engine.max_new_tokens
        or not reference.rows
        or reference.rows.keys() != engine.rows.keys()
    ):
        raise ValueError("Runs must use the same model, decoding settings and problem IDs.")
    total = len(reference.rows)
    different = [
        prompt_id
        for prompt_id, row in engine.rows.items()
        if row["token_ids"] != reference.rows[prompt_id]["token_ids"]
    ]
    both_right, engine_only, ref_only, both_wrong = paired_counts(engine, reference)
    print(f"Exact token matches including EOS: {total - len(different)}/{total}")
    print(f"Accuracy: reference {reference.correct}/{total}, engine {engine.correct}/{total}")
    print(
        f"Both right {both_right}, engine only {engine_only}, "
        f"reference only {ref_only}, both wrong {both_wrong}"
    )
    print(f"McNemar p = {format_p_value(mcnemar_p_value(engine_only, ref_only))}")
    if different:
        print(f"Different token sequences: {', '.join(different)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("results", type=Path, nargs="?", help="folder written by eval/gsm8k.py")
    mode.add_argument(
        "--compare-engine", type=Path, nargs=2, metavar=("REFERENCE_META", "ENGINE_META")
    )
    parser.add_argument(
        "--charts", type=Path, default=Path("docs/report"), help="folder for the charts"
    )
    args = parser.parse_args()

    if args.compare_engine:
        try:
            compare_engine(*args.compare_engine)
        except ValueError as exc:
            parser.error(str(exc))
        return

    runs = load_runs(args.results)
    print_settings_table(runs)
    print_paired_table(runs)
    args.charts.mkdir(parents=True, exist_ok=True)
    threshold_chart = args.charts / "speed-vs-accuracy.png"
    commit_rule_chart = args.charts / "commit-rules.png"
    draw_threshold_chart(runs, threshold_chart)
    wrote_commit_chart = draw_commit_rule_chart(runs, commit_rule_chart)
    print(f"\n{threshold_chart}")
    if wrote_commit_chart:
        print(commit_rule_chart)
    else:
        print("Skipping commit-rules chart: no commit-rule runs found.")


if __name__ == "__main__":
    main()
