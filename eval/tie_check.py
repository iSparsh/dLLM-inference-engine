"""Check that an engine run's AR differences start at near-ties (docs/specs/accuracy.md, Problem 6).

For each problem whose token ids differ from the reference run, recomputes the reference
logits at the first different token and prints how far apart the two tokens' logits are,
in bf16 steps of the top logit. Note: uses an uncached full-prefix forward pass
(`model(prefix[None])`) rather than KV-cached `ar_decode`, so BF16 accumulation can differ
by 1-2 ULPs from cached decode on exact ties.

Example: uv run python eval/tie_check.py results/gsm8k_engine/<run>.jsonl results/gsm8k/<run>.jsonl
"""

import argparse
import json
from pathlib import Path

import torch

from dllm.models import load
from dllm.prompts import gsm8k_prompt_ids

PROBLEMS = Path(__file__).resolve().parents[1] / "eval/gsm8k_100.jsonl"
BF16_MANTISSA_BITS = 7


def load_rows(rows_path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    return {row["prompt_id"]: row for row in rows}


def first_different_token(reference_ids: list[int], engine_ids: list[int]) -> int | None:
    pairs = zip(reference_ids, engine_ids)
    return next((index for index, (left, right) in enumerate(pairs) if left != right), None)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("engine_run", type=Path, help="rows of one --engine ours run")
    parser.add_argument("reference_run", type=Path, help="rows of its reference run")
    args = parser.parse_args()

    engine_rows, reference_rows = load_rows(args.engine_run), load_rows(args.reference_run)
    meta = json.loads(args.engine_run.with_suffix(".meta.json").read_text())
    if meta.get("model") != "ar":
        raise ValueError(f"tie_check only supports model='ar' runs, got {meta.get('model')!r}.")
    problems = [json.loads(line) for line in PROBLEMS.read_text().splitlines() if line.strip()]
    questions = {problem["id"]: problem["question"] for problem in problems}
    model, tokenizer = load(meta["model"])

    print("# Logit gap estimated from uncached full-prefix forward passes")
    print("| Problem | First different token | Gap in bf16 steps | Top token is one of the two |")
    print("|---|---|---|---|")
    for prompt_id, engine_row in engine_rows.items():
        reference_ids = reference_rows[prompt_id]["token_ids"]
        engine_ids = engine_row["token_ids"]
        if reference_ids == engine_ids:
            continue
        position = first_different_token(reference_ids, engine_ids)
        if position is None:
            print(f"| {prompt_id} | one output is a prefix of the other | | |")
            continue
        prompt_ids = gsm8k_prompt_ids(tokenizer, questions[prompt_id], model.device)
        prefix = torch.cat((prompt_ids, prompt_ids.new_tensor(reference_ids[:position])))
        with torch.inference_mode():
            logits = model(prefix[None]).logits[0, -1].float()
        top = logits.max()
        bf16_step = 2.0 ** (torch.floor(torch.log2(top.abs())) - BF16_MANTISSA_BITS)
        candidates = (reference_ids[position], engine_ids[position])
        gap = (logits[candidates[0]] - logits[candidates[1]]).abs() / bf16_step
        top_is_candidate = int(logits.argmax()) in candidates
        print(f"| {prompt_id} | {position} | {gap:.0f} | {top_is_candidate} |")


if __name__ == "__main__":
    main()
