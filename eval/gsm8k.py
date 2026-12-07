"""Run GSM8K-100 on one model setting and grade it (docs/specs/accuracy.md, Problem 2).

Writes one results row per problem (docs/INTERFACES.md §6) plus the generated text.

Example: uv run python eval/gsm8k.py --model dllm --tau 0.9 --limit 2
The P4 commit rules are experimental: --stable-guess 0.5 or --look-ahead 0.98.
Our engine: --engine ours, optionally with --ours select_commit,silu_mul (or all) for our kernels.
"""

import argparse
import json
import random
import re
import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor
from transformers import PreTrainedModel

from dllm import ops
from dllm.commit_rules import CommitRule, StableGuess, look_ahead
from dllm.config import BLOCK, SUB_BLOCK
from dllm.models import load
from dllm.prompts import gsm8k_prompt_ids
from dllm.reference_decode import ar_decode, decode
from dllm.results import ResultWriter

PROBLEMS = Path(__file__).resolve().parents[1] / "eval/gsm8k_100.jsonl"
ANSWER_MARKER = "####"
NUMBER = re.compile(r"(?<!\d)-?\$?\d[\d,]*(?:\.\d+)?")

Decoder = Callable[[Tensor], tuple[Tensor, int]]


def extract_answer(generated_text: str) -> str | None:
    """The first number after the marker, or the last number when there is no marker."""
    _, marker, after_marker = generated_text.partition(ANSWER_MARKER)
    numbers = NUMBER.findall(after_marker if marker else generated_text)
    if not numbers:
        return None
    answer = numbers[0] if marker else numbers[-1]
    return answer.replace(",", "").replace("$", "")


def is_correct(predicted: str | None, gold: str) -> bool:
    return predicted is not None and float(predicted) == float(gold)


def prefill_passes(model_name: str, prompt_tokens: int) -> int:
    return 1 if model_name == "ar" or prompt_tokens > BLOCK else 0


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def commit_rule(args: argparse.Namespace) -> CommitRule | None:
    if args.stable_guess is not None:
        return StableGuess(args.stable_guess)
    if args.look_ahead is not None:
        return look_ahead(args.look_ahead)
    return None


def reference_decoder(
    model: PreTrainedModel,
    model_name: str,
    max_new_tokens: int,
    tau: float,
    rule: CommitRule | None,
) -> Decoder:
    """Output ids, prompt included, and passes after prefill counted on the model."""

    def run(prompt_ids: Tensor) -> tuple[Tensor, int]:
        forward_calls = 0

        def count_forward_call(*_: object) -> None:
            nonlocal forward_calls
            forward_calls += 1

        hook = model.register_forward_hook(count_forward_call)
        try:
            if model_name == "dllm":
                output_ids = decode(
                    model, prompt_ids, max_new_tokens, tau, extra_commits=rule
                )
            else:
                output_ids = ar_decode(model, prompt_ids, max_new_tokens)
        finally:
            hook.remove()
        prefill = prefill_passes(model_name, len(prompt_ids))
        return output_ids, forward_calls - prefill

    return run


def engine_decoder(
    model: PreTrainedModel,
    model_name: str,
    max_new_tokens: int,
    tau: float,
    longest_prompt: int,
    bucket: int | None = None,
    packed_qkv: bool = False,
    early_stop: bool = True,
    p2: bool = False,
) -> tuple[Decoder, dict]:
    """The decoder, which returns output ids with the prompt and passes after prefill as
    the engine counts them, and the engine settings to record with the results."""
    from dllm.engine import Engine

    longest_sequence = longest_prompt + max_new_tokens + BLOCK
    engine = Engine(
        model,
        model_name,
        capacity=longest_sequence,
        bucket=bucket,
        packed_qkv=packed_qkv,
        early_stop=early_stop,
        p2=p2,
    )
    engine.prepare(longest_sequence, tau)

    def run(prompt_ids: Tensor) -> tuple[Tensor, int]:
        if model_name == "dllm":
            output_ids = engine.generate(prompt_ids, max_new_tokens, tau)
        else:
            output_ids = engine.ar_generate(prompt_ids, max_new_tokens)
        return output_ids, engine.stats.passes

    if model_name == "dllm":
        run.last_stats = lambda: {
            "p2_attempts": engine.stats.p2_attempts,
            "p2_hits": engine.stats.p2_hits,
        }
    engine_metadata = {
        "capacity": engine.capacity,
        "bucket": engine.effective_bucket,
        "graphs": engine.graphs,
        "captures": engine.stats.captures,
        "packed_qkv": engine.packed_qkv,
        "early_stop": engine.early_stop if model_name == "dllm" else None,
        "p2": engine.p2 if model_name == "dllm" else False,
        "prefill_attention": engine.prefill_attention,
    }
    return run, engine_metadata


def generate(run_decoder: Decoder, prompt_ids: Tensor) -> tuple[Tensor, int, float]:
    """Generated token ids, passes after prefill, and wall-clock milliseconds."""
    synchronize()
    start = time.perf_counter()
    output_ids, passes = run_decoder(prompt_ids)
    synchronize()
    ms_total = 1000 * (time.perf_counter() - start)
    return output_ids[len(prompt_ids) :], passes, ms_total


def select_problems(
    all_problems: list[dict],
    *,
    limit: int | None = None,
    seed: int | None = None,
    n: int | None = None,
) -> list[dict]:
    """Select the full set, a prefix (`limit`), or a sorted seeded random subset (`seed`, `n`)."""
    if limit is not None and (seed is not None or n is not None):
        raise ValueError("--limit cannot be combined with --seed or --n")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        return all_problems[:limit]
    if (seed is None) != (n is None):
        raise ValueError("--seed and --n must be specified together")
    if seed is not None and n is not None:
        if n < 1 or n > len(all_problems):
            raise ValueError(f"--n must be between 1 and {len(all_problems)}")
        indices = sorted(random.Random(seed).sample(range(len(all_problems)), n))
        return [all_problems[i] for i in indices]
    return list(all_problems)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=["dllm", "ar"], default="dllm")
    parser.add_argument("--engine", choices=["reference", "ours"], default="reference")
    parser.add_argument(
        "--ours",
        default="",
        metavar="OPS",
        help="with --engine ours: comma-separated ops to run on our CUDA kernels, or 'all'",
    )
    parser.add_argument("--tau", type=float, default=0.9, help="dLLM threshold")
    parser.add_argument(
        "--bucket",
        type=int,
        default=None,
        help="Engine attention cache bucket (default: auto; 0 disables)",
    )
    parser.add_argument(
        "--packed-qkv",
        action="store_true",
        help="Engine: pack Q/K/V weights into one linear call during decode",
    )
    parser.add_argument(
        "--no-p1",
        action="store_true",
        help="Engine: disable P1 early stop on EOS (finish the current block and commit)",
    )
    parser.add_argument(
        "--p2",
        action="store_true",
        help="Engine: fuse each commit pass with the next block's window-0 denoise pass",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, help="run only the first N problems")
    parser.add_argument("--seed", type=int, default=None, help="random subset seed (with --n)")
    parser.add_argument("--n", type=int, default=None, help="random subset size (with --seed)")
    extra_commits = parser.add_mutually_exclusive_group()
    extra_commits.add_argument(
        "--stable-guess",
        type=float,
        metavar="CONFIDENCE",
        help="P4: also commit window slots whose guess repeats, above this confidence",
    )
    extra_commits.add_argument(
        "--look-ahead",
        type=float,
        metavar="CONFIDENCE",
        help="P4: also commit slots after the window above this confidence",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/gsm8k"), help="results folder"
    )
    args = parser.parse_args()
    rule = commit_rule(args)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.model == "ar" and rule is not None:
        parser.error("--stable-guess and --look-ahead apply to the dLLM only")
    if (args.no_p1 or args.p2) and (args.model != "dllm" or args.engine != "ours"):
        parser.error("--no-p1 and --p2 apply to --model dllm --engine ours only")
    if args.model == "dllm" and args.max_new_tokens < BLOCK:
        parser.error(
            f"--max-new-tokens must be at least {BLOCK}: the dLLM generates whole blocks"
        )
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")
    our_kernels = (
        list(ops.available())
        if args.ours == "all"
        else [name for name in args.ours.split(",") if name]
    )
    if args.engine == "reference" and our_kernels:
        parser.error("--ours applies to --engine ours only")
    if args.engine == "reference" and (args.bucket is not None or args.packed_qkv):
        parser.error("--bucket and --packed-qkv apply to --engine ours only")
    if args.engine == "ours" and rule is not None:
        parser.error("--stable-guess and --look-ahead run on the reference engine only")
    for name in our_kernels:
        if name not in ops.available():
            parser.error(f"--ours takes ops from {list(ops.available())}")
    if our_kernels and not torch.cuda.is_available():
        parser.error("--ours requires a CUDA device")
    for name in our_kernels:
        ops.set_backend(name, "ours")

    all_problems = [
        json.loads(line) for line in PROBLEMS.read_text().splitlines() if line.strip()
    ]
    try:
        problems = select_problems(
            all_problems, limit=args.limit, seed=args.seed, n=args.n
        )
    except ValueError as exc:
        parser.error(str(exc))

    model, tokenizer = load(args.model)
    prompts = {
        problem["id"]: gsm8k_prompt_ids(tokenizer, problem["question"], model.device)
        for problem in problems
    }
    if args.model == "dllm":
        decoding = {
            "tau": args.tau,
            "block_size": BLOCK,
            "sub_block": SUB_BLOCK,
            "stable_guess": args.stable_guess,
            "look_ahead": args.look_ahead,
        }
    else:
        decoding = {"tau": None}
    engine_metadata: dict = {}
    if args.engine == "ours":
        longest_prompt = max(len(prompt_ids) for prompt_ids in prompts.values())
        run_decoder, engine_metadata = engine_decoder(
            model,
            args.model,
            args.max_new_tokens,
            args.tau,
            longest_prompt,
            bucket=args.bucket,
            packed_qkv=args.packed_qkv,
            early_stop=not args.no_p1,
            p2=args.p2,
        )
    else:
        run_decoder = reference_decoder(
            model, args.model, args.max_new_tokens, args.tau, rule
        )

    # Untimed warm-up, so the first timed problem does not pay start-up costs.
    generate(run_decoder, prompts[problems[0]["id"]])

    subset_metadata = (
        {
            "subset_seed": args.seed,
            "subset_n": args.n,
            "problem_ids": [problem["id"] for problem in problems],
        }
        if args.seed is not None
        else {}
    )
    writer = ResultWriter(
        args.out.name,
        {
            "engine": args.engine,
            "model": args.model,
            "max_new_tokens": args.max_new_tokens,
            **decoding,
            **engine_metadata,
            **subset_metadata,
        },
        root=args.out.parent,
    )

    correct_count = 0
    for problem in problems:
        prompt_ids = prompts[problem["id"]]
        generated_ids, passes, ms_total = generate(run_decoder, prompt_ids)
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        predicted = extract_answer(text)
        correct = is_correct(predicted, problem["answer"])
        correct_count += correct
        extra_stats = run_decoder.last_stats() if hasattr(run_decoder, "last_stats") else {}
        writer.write(
            {
                "prompt_id": problem["id"],
                "prompt_tokens": len(prompt_ids),
                "prefill_passes": prefill_passes(args.model, len(prompt_ids)),
                "gen_tokens": len(generated_ids),
                "passes": passes,
                "ms_total": ms_total,
                "ms_per_pass": ms_total / passes if passes else None,
                "tok_per_s": 1000 * len(generated_ids) / ms_total,
                **extra_stats,
                "pred": predicted,
                "gold": problem["answer"],
                "correct": correct,
                "text": text,
                "token_ids": generated_ids.tolist(),
            }
        )
        print(
            f"{problem['id']} correct={correct} pred={predicted} "
            f"gold={problem['answer']} passes={passes} ms={ms_total:.0f}",
            flush=True,
        )
    print(f"accuracy {correct_count}/{len(problems)}")
    print(writer.path)


if __name__ == "__main__":
    main()
