"""Measure CUDA llama.cpp synthetic and real-prompt throughput for Qwen2.5-1.5B-Instruct.

Runs two complementary checks when the prebuilt CUDA llama.cpp binaries and GGUF checkpoints
are present:
  1. Synthetic `llama-bench` (`-p 128 -n 128 -fa 1 -ngl 99`) for BF16 and F16 GGUF checkpoints.
  2. Real-prompt `llama-cli` (`-ngl 99 -fa on --temp 0 --repeat-penalty 1.0 -st -v`) on the
     same 10 GSM8K-100 and 10 prose prompts used in `bench/run_grid.py`, computing both
     pure-decode tok/s and end-to-end (prompt + decode) tok/s.

Writes `results/<out_dir>/llama_bench.json`, `llama_cli_prompts.jsonl`, and `.meta.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

from dllm.prompts import INSTRUCTION
from dllm.results import ac_online, check_power, git_sha, power_profile
from dllm.timing import gpu_state

DEFAULT_LLAMA_BENCH = os.environ.get(
    "LLAMA_BENCH", "/home/sparsh/Documents/ece759-plan-tests/llama.cpp/build/bin/llama-bench"
)
DEFAULT_LLAMA_CLI = os.environ.get(
    "LLAMA_CLI", "/home/sparsh/Documents/ece759-plan-tests/llama.cpp/build/bin/llama-cli"
)
DEFAULT_BF16_GGUF = os.environ.get(
    "LLAMA_BF16_GGUF", "/home/sparsh/Documents/ece759-plan-tests/gguf/qwen2.5-1.5b-instruct-bf16.gguf"
)
DEFAULT_F16_GGUF = os.environ.get(
    "LLAMA_F16_GGUF", "/home/sparsh/Documents/ece759-plan-tests/gguf/qwen2.5-1.5b-instruct-f16.gguf"
)

_TIMING_LINE_RE = re.compile(
    r"\[\s*Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s\s*\]"
)


def parse_llama_bench_json(raw: str) -> dict:
    """Extract pp128 and tg128 statistics from `llama-bench -o json` output."""
    items = json.loads(raw)
    if not items:
        raise ValueError("Empty llama-bench JSON output")
    pp = [x for x in items if x.get("n_prompt") and not x.get("n_gen")]
    tg = [x for x in items if x.get("n_gen") and not x.get("n_prompt")]
    sample = items[0]
    out: dict = {
        "build_commit": sample.get("build_commit"),
        "gpu_info": sample.get("gpu_info"),
        "model_type": sample.get("model_type"),
        "model_filename": sample.get("model_filename"),
        "flash_attn": sample.get("flash_attn"),
        "n_gpu_layers": sample.get("n_gpu_layers"),
    }
    if pp:
        out["pp128"] = {
            "n_prompt": pp[0]["n_prompt"],
            "avg_ts": round(float(pp[0]["avg_ts"]), 2),
            "stddev_ts": round(float(pp[0]["stddev_ts"]), 2),
            "samples_ts": [round(float(v), 2) for v in pp[0].get("samples_ts", [])],
        }
    if tg:
        out["tg128"] = {
            "n_gen": tg[0]["n_gen"],
            "avg_ts": round(float(tg[0]["avg_ts"]), 2),
            "stddev_ts": round(float(tg[0]["stddev_ts"]), 2),
            "samples_ts": [round(float(v), 2) for v in tg[0].get("samples_ts", [])],
        }
    return out


def parse_llama_cli_verbose(output: str) -> dict:
    """Parse exact prompt/decode token counts and timings from `llama-cli -v` logs."""
    last_verbose: dict | None = None
    for line in output.splitlines():
        idx = line.find("data: ")
        if idx == -1:
            continue
        payload = line[idx + len("data: ") :].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "__verbose" in obj:
            last_verbose = obj["__verbose"]

    if last_verbose is not None and "timings" in last_verbose:
        t = last_verbose["timings"]
        prompt_n = int(t["prompt_n"])
        gen_n = int(t["predicted_n"])
        prompt_ms = float(t["prompt_ms"])
        decode_ms = float(t["predicted_ms"])
        total_ms = prompt_ms + decode_ms
        return {
            "prompt_tokens": prompt_n,
            "gen_tokens": gen_n,
            "prompt_ms": round(prompt_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "ms_total": round(total_ms, 2),
            "prompt_tok_per_s": round(float(t.get("prompt_per_second", 0.0)), 2),
            "decode_tok_per_s": round(float(t.get("predicted_per_second", 0.0)), 2),
            "tok_per_s": round(gen_n * 1000.0 / total_ms, 2) if total_ms > 0 else 0.0,
            "stop_type": last_verbose.get("stop_type"),
        }

    m = _TIMING_LINE_RE.search(output)
    if m:
        return {
            "prompt_tokens": None,
            "gen_tokens": None,
            "prompt_ms": None,
            "decode_ms": None,
            "ms_total": None,
            "prompt_tok_per_s": round(float(m.group(1)), 2),
            "decode_tok_per_s": round(float(m.group(2)), 2),
            "tok_per_s": None,
            "stop_type": None,
        }
    raise ValueError("Could not parse timing data from llama-cli output")


def check_laptop_power(skip: bool) -> None:
    check_power(skip=skip, require_ac=False)


def run_llama_bench(bin_path: str, gguf_path: str, repeats: int) -> dict:
    """Run llama-bench -p 128 -n 128 -fa 1 -ngl 99 and parse its JSON output."""
    cmd = [
        bin_path,
        "-m",
        gguf_path,
        "-ngl",
        "99",
        "-fa",
        "1",
        "-p",
        "128",
        "-n",
        "128",
        "-r",
        str(repeats),
        "-o",
        "json",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return parse_llama_bench_json(res.stdout)


def run_llama_cli_prompt(
    bin_path: str, gguf_path: str, user_prompt: str, max_new_tokens: int
) -> dict:
    """Run one single-turn greedy prompt through llama-cli -v and parse timings."""
    cmd = [
        bin_path,
        "-m",
        gguf_path,
        "-ngl",
        "99",
        "-fa",
        "on",
        "--temp",
        "0",
        "--repeat-penalty",
        "1.0",
        "-n",
        str(max_new_tokens),
        "-st",
        "--simple-io",
        "--no-display-prompt",
        "--show-timings",
        "-v",
        "-p",
        user_prompt,
    ]
    tic = time.perf_counter()
    res = subprocess.run(
        cmd,
        check=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    wall_ms = (time.perf_counter() - tic) * 1000.0
    parsed = parse_llama_cli_verbose(res.stdout + "\n" + res.stderr)
    parsed["wall_ms_including_load"] = round(wall_ms, 2)
    return parsed


def load_suite_prompts(suite: str, limit: int) -> list[tuple[str, str]]:
    if suite == "gsm8k":
        items = [json.loads(l) for l in Path("eval/gsm8k_100.jsonl").read_text().splitlines()[:limit]]
        return [(item["id"], f"{item['question']}\n{INSTRUCTION}") for item in items]
    items = [json.loads(l) for l in Path("eval/prose_prompts.jsonl").read_text().splitlines()[:limit]]
    return [(item["id"], item["prompt"]) for item in items]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--llama-bench", default=DEFAULT_LLAMA_BENCH)
    p.add_argument("--llama-cli", default=DEFAULT_LLAMA_CLI)
    p.add_argument("--bf16-gguf", default=DEFAULT_BF16_GGUF)
    p.add_argument("--f16-gguf", default=DEFAULT_F16_GGUF)
    p.add_argument("--out-dir", default="llamacpp_4060")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--prompts", type=int, default=10)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--no-real-prompts", action="store_true")
    p.add_argument("--skip-power-check", action="store_true")
    a = p.parse_args()

    check_laptop_power(a.skip_power_check)
    out_path = Path("results") / a.out_dir
    out_path.mkdir(parents=True, exist_ok=True)

    # Warm GPU via llama-bench before sampling clocks so boosted SM/memory clocks are recorded.
    bf16_res = run_llama_bench(a.llama_bench, a.bf16_gguf, a.repeats)
    f16_res = run_llama_bench(a.llama_bench, a.f16_gguf, a.repeats)
    bench_summary = {
        "meta": {
            **gpu_state(),
            "power_profile": power_profile(),
            "ac_online": ac_online(),
            "git_sha": git_sha(),
            "repeats": a.repeats,
            "flash_attn": 1,
            "n_gpu_layers": 99,
        },
        "bf16": bf16_res,
        "f16": f16_res,
    }
    (out_path / "llama_bench.json").write_text(json.dumps(bench_summary, indent=2) + "\n")
    print(json.dumps(bench_summary, indent=2))

    if a.no_real_prompts:
        for stale in ("llama_cli_prompts.jsonl", "llama_cli_prompts.meta.json"):
            (out_path / stale).unlink(missing_ok=True)
        return

    rows: list[dict] = []
    suite_totals: dict[str, dict] = {}
    for suite in ("gsm8k", "prose"):
        suite_rows: list[dict] = []
        for pid, text in load_suite_prompts(suite, a.prompts):
            check_laptop_power(a.skip_power_check)
            rec = run_llama_cli_prompt(a.llama_cli, a.bf16_gguf, text, a.max_new_tokens)
            row = {"suite": suite, "prompt_id": pid, **rec}
            rows.append(row)
            suite_rows.append(row)
            print(row, flush=True)
        tot_tok = sum(r["gen_tokens"] for r in suite_rows if r["gen_tokens"] is not None)
        tot_dec_tok = sum(max(r["gen_tokens"] - 1, 0) for r in suite_rows if r["gen_tokens"] is not None)
        tot_ms = sum(r["ms_total"] for r in suite_rows if r["ms_total"] is not None)
        tot_dec_ms = sum(r["decode_ms"] for r in suite_rows if r["decode_ms"] is not None)
        suite_totals[suite] = {
            "prompts": len(suite_rows),
            "total_tokens": tot_tok,
            "total_ms": round(tot_ms, 2),
            "decode_ms": round(tot_dec_ms, 2),
            "e2e_tok_per_s": round(tot_tok * 1000.0 / tot_ms, 2) if tot_ms > 0 else 0.0,
            "decode_tok_per_s": round(tot_dec_tok * 1000.0 / tot_dec_ms, 2) if tot_dec_ms > 0 else 0.0,
        }

    (out_path / "llama_cli_prompts.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    meta = {
        **gpu_state(),
        "power_profile": power_profile(),
        "ac_online": ac_online(),
        "git_sha": git_sha(),
        "gguf": a.bf16_gguf,
        "build_commit": bench_summary["bf16"].get("build_commit"),
        "max_new_tokens": a.max_new_tokens,
        "suite_totals": suite_totals,
    }
    (out_path / "llama_cli_prompts.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Suite totals:", json.dumps(suite_totals, indent=2))


if __name__ == "__main__":
    main()
