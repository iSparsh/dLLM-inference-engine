"""Time end-to-end generation on GSM8K-100 prompts and write one results row per prompt.

The first waterfall bars (docs/specs/engine.md Problem 2e): NVIDIA's reference
generate() and the stage-1 engine (static cache + CUDA Graphs, stock ops), on the same
prompts and settings. Times are wall clock from the prompt ids on the GPU to the output
ids on the GPU, synchronized at both ends; ms_per_pass divides by every forward pass,
prefill included. Token counts run through the first stop token.

  uv run python bench/bench_generate.py --engine reference --model dllm --tau 0.9
  uv run python bench/bench_generate.py --engine ours --model dllm --tau 0.9
  uv run python bench/bench_generate.py --engine ours --ours silu_mul,select_commit
"""

import argparse
import functools
import json
import time
from pathlib import Path

import torch

from dllm import ops
from dllm.config import BLOCK, EOS
from dllm.engine import Engine
from dllm.models import load
from dllm.prompts import gsm8k_prompt_ids, prose_prompt_ids
from dllm.results import ResultWriter


def load_prompt_items(prompts_file: Path, count: int | None = None) -> list[dict]:
    """Load prompt dicts from JSONL, optionally truncated to the first count items."""
    lines = [l for l in prompts_file.read_text().splitlines() if l.strip()]
    if count is not None:
        lines = lines[:count]
    return [json.loads(l) for l in lines]


def build_prompt_ids(tok, item: dict, prompt_kind: str, device: torch.device) -> torch.Tensor:
    """Format one prompt item with the GSM8K or prose template."""
    if prompt_kind == "gsm8k":
        return gsm8k_prompt_ids(tok, item["question"], device)
    text = item.get("prompt") if "prompt" in item else item["question"]
    return prose_prompt_ids(tok, text, device)


def through_stop(out: torch.Tensor, n: int, stops: set[int]) -> int:
    """Generated tokens up to and including the first stop token."""
    for i, token in enumerate(out[n:].tolist()):
        if token in stops:
            return i + 1
    return len(out) - n


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["dllm", "ar"], default="dllm")
    p.add_argument("--engine", choices=["reference", "ours"], default="ours")
    p.add_argument("--tau", type=float, default=0.9)
    p.add_argument("--prompts", type=int, default=10)
    p.add_argument(
        "--prompts-file",
        default="eval/gsm8k_100.jsonl",
        help="JSONL prompt file ('question' or 'prompt' key)",
    )
    p.add_argument(
        "--prompt-kind",
        choices=["gsm8k", "prose"],
        default="gsm8k",
        help="Prompt template: gsm8k appends #### instruction; prose uses raw user prompt",
    )
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--capacity", type=int, default=1024)
    p.add_argument(
        "--bucket",
        type=int,
        default=None,
        help="Attention cache bucket (default: auto, drops buckets when K2 is on; 0 disables)",
    )
    p.add_argument(
        "--packed-qkv",
        action="store_true",
        help="Pack Q/K/V weights into one linear call during decode",
    )
    p.add_argument(
        "--no-p1",
        action="store_true",
        help="Disable P1 early stop on EOS (finish the current block and commit)",
    )
    p.add_argument(
        "--p2",
        action="store_true",
        help="Enable P2 64-row fused commit and next-block window-0 denoise pass",
    )
    p.add_argument("--tag", default="", help="Optional experiment tag stored in metadata")
    p.add_argument(
        "--repeat", type=int, default=None, help="Optional repeat index stored in metadata"
    )
    p.add_argument("--ours", default="", help="ops to run on the CUDA backend: comma list or 'all'")
    p.add_argument("--out-dir", default="engine", help="experiment folder under results/")
    a = p.parse_args()
    if a.prompts < 1:
        p.error("--prompts must be at least 1")
    if (a.no_p1 or a.p2) and a.model != "dllm":
        p.error("--no-p1 and --p2 apply to --model dllm only")
    if (a.no_p1 or a.p2) and a.engine != "ours":
        p.error("--no-p1 and --p2 apply to --engine ours only")
    names = list(ops.available()) if a.ours == "all" else [n for n in a.ours.split(",") if n]
    if a.engine == "reference" and names:
        p.error("--ours applies to --engine ours only")
    for name in names:
        ops.set_backend(name, "ours")

    model, tok = load(a.model, local_only=True)
    items = load_prompt_items(Path(a.prompts_file), a.prompts)
    prompts = [build_prompt_ids(tok, item, a.prompt_kind, model.device) for item in items]
    if a.model == "dllm":
        stops = {EOS}
    else:
        eos = model.generation_config.eos_token_id
        stops = {eos} if isinstance(eos, int) else set(eos)

    calls = 0
    if a.engine == "reference":
        kw = dict(max_new_tokens=a.max_new_tokens)
        if a.model == "dllm":
            kw.update(threshold=a.tau, block_size=BLOCK, small_block_size=8, use_block_cache=False)
        else:
            kw.update(do_sample=False, repetition_penalty=1.0)
        original = model.forward

        @functools.wraps(original)
        def counted(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        model.forward = counted

        def run(ids: torch.Tensor) -> tuple[torch.Tensor, int]:
            nonlocal calls
            calls = 0
            extra = {"attention_mask": torch.ones_like(ids[None])} if a.model == "ar" else {}
            return model.generate(ids[None], **kw, **extra)[0], calls
    else:
        engine = Engine(
            model,
            a.model,
            capacity=a.capacity,
            bucket=a.bucket,
            packed_qkv=a.packed_qkv,
            early_stop=not a.no_p1,
            p2=a.p2,
        )
        engine.prepare(max(len(i) for i in prompts) + a.max_new_tokens + BLOCK, a.tau)

        def run(ids: torch.Tensor) -> tuple[torch.Tensor, int]:
            if a.model == "dllm":
                out = engine.generate(ids, a.max_new_tokens, a.tau)
            else:
                out = engine.ar_generate(ids, a.max_new_tokens)
            prefill = int(a.model == "ar" or len(ids) > BLOCK)
            return out, engine.stats.passes + prefill

    # Warm up before the writer so captures are final and the clocks are sampled warm.
    run(prompts[0])
    ours = a.engine == "ours"
    writer = ResultWriter(
        a.out_dir,
        {
            "tag": a.tag or None,
            "repeat": a.repeat,
            "suite": a.prompt_kind,
            "prompts_file": str(a.prompts_file),
            "engine": "hf" if a.engine == "reference" else "ours",
            "model": a.model,
            "tau": a.tau if a.model == "dllm" else None,
            "block_size": BLOCK if a.model == "dllm" else 1,
            "sub_block": 8 if a.model == "dllm" else None,
            "max_new_tokens": a.max_new_tokens,
            "capacity": a.capacity if ours else None,
            "bucket": engine.effective_bucket if ours else None,
            "graphs": ours,
            "packed_qkv": a.packed_qkv if ours else False,
            "early_stop": (not a.no_p1) if (ours and a.model == "dllm") else None,
            "p2": a.p2 if (ours and a.model == "dllm") else False,
            "captures": engine.stats.captures if ours else None,
            "prefill_attention": engine.prefill_attention if ours else None,
        },
    )
    total_ms = total_tokens = 0.0
    for item, ids in zip(items, prompts):
        torch.cuda.synchronize()
        tic = time.perf_counter()
        out, passes = run(ids)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - tic) * 1000
        gen = through_stop(out, len(ids), stops)
        row = {
            "prompt_id": item["id"],
            "prompt_tokens": len(ids),
            "gen_tokens": gen,
            "passes": passes,
            "ms_total": round(ms, 2),
            "ms_per_pass": round(ms / passes, 3),
            "tok_per_s": round(gen * 1000 / ms, 2),
            "tokens_per_pass": round(gen / passes, 4),
        }
        if ours and a.model == "dllm":
            row.update(
                {
                    "denoise": engine.stats.denoise,
                    "commit": engine.stats.commit,
                    "p2_attempts": engine.stats.p2_attempts,
                    "p2_hits": engine.stats.p2_hits,
                }
            )
        writer.write(row)
        total_ms += ms
        total_tokens += gen
        print(row, flush=True)
    print(f"{a.engine} {a.model}: {total_tokens * 1000 / total_ms:.2f} tok/s over {len(items)} prompts -> {writer.path}")


if __name__ == "__main__":
    main()
