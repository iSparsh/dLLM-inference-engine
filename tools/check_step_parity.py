"""Step-level verification for ops that are not bit-exact (docs/report/integration-m2.md).

`block_attention` and `add_rmsnorm` accumulate in a different order than PyTorch, so a
full-generation token match is the wrong first test. This tool runs the first two layers of
the three-layer method on live activations from a real GSM8K prompt, plus two engine checks:

1. Contract on a live pass (INTERFACES.md §3). Replay one real denoise (or AR) pass layer by
   layer on the stock path, so errors never cascade. Every `add_rmsnorm` call (57 for 28
   layers plus the final norm) must leave a bit-identical residual and put >= 99.9% of
   `normed` within 1 bf16 ulp. Every `block_attention` call is compared with an fp32 oracle
   and with stock bf16 attention. Then the whole pass runs with and without --ours from the
   same cache: max logits difference and top-1 agreement on the active window.
2. Stale-slot invariance: fill every cache slot past the query rows with NaN and check that
   the --ours pass is finite and bitwise equal to the same pass with zeros there.
3. Eager vs graph: the same --ours engine with and without CUDA Graphs must agree exactly.
4. First diverging pass: step a stock engine and an --ours engine through the prompt pass by
   pass, find the first pass whose committed tokens differ, and replay that pass from the
   stock engine's saved cache under both backends. A decision that flips there is a
   threshold crossing (p vs bf16 tau) or a near-tied logit pair, not stale cache or graph
   aliasing.

Example: uv run python tools/check_step_parity.py --ours add_rmsnorm,block_attention
Needs a CUDA GPU, the CUDA toolkit for the extension and cached checkpoints. Writes
results/step_parity/<run_id>.jsonl (+ .meta.json) and exits 1 if a hard check fails.
"""

import argparse
import inspect
import json
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

PROBLEMS = Path("eval/gsm8k_100.jsonl")
CONTRACT_OPS = ("add_rmsnorm", "block_attention")
ATTENTION_TOL = 0.02
NORM_MIN_FRACTION = 0.999
MIN_PASS_INDEX = 3  # first real denoise/AR pass used as the live state


def first_divergence(stock: list[dict], ours: list[dict]) -> int | None:
    """Index of the first pass whose state or outcome differs, or None if the runs agree."""
    keys = ("kind", "q_start", "ids", "window", "ids_after", "seed")
    for i, (a, b) in enumerate(zip(stock, ours)):
        if any(a[k] != b[k] for k in keys):
            return i
    return None if len(stock) == len(ours) else min(len(stock), len(ours))


def tau_bf16(tau: float) -> float:
    import torch

    return float(torch.tensor(tau).bfloat16())


def parse_ours(spec: str, available: list[str], parser: argparse.ArgumentParser) -> list[str]:
    names = available if spec == "all" else [n for n in spec.split(",") if n]
    if not names:
        parser.error("--ours must name at least one op")
    for name in names:
        if name not in available:
            parser.error(f"--ours takes ops from {available}, or 'all'")
    return names


def engine_kwargs(engine_cls: type, **wanted: object) -> tuple[dict, list[str]]:
    """Keep the constructor arguments this Engine accepts (see tools/profile_engine.py)."""
    accepted = inspect.signature(engine_cls.__init__).parameters
    keep = {k: v for k, v in wanted.items() if k in accepted and v is not None}
    dropped = [k for k, v in wanted.items() if v not in (None, False) and k not in accepted]
    return keep, dropped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=["dllm", "ar"], default="dllm")
    parser.add_argument(
        "--ours", required=True, help="comma-separated ops to run on our kernels, or 'all'"
    )
    parser.add_argument("--tau", type=float, default=0.9, help="dLLM threshold")
    parser.add_argument(
        "--prompt-index", type=int, default=0, help="line of eval/gsm8k_100.jsonl"
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--capacity", type=int, default=1024)
    parser.add_argument("--packed-qkv", action="store_true", help="if the Engine supports it")
    parser.add_argument("--out-dir", type=Path, default=Path("results/step_parity"))
    return parser


def main() -> None:
    import torch

    from dllm import ops

    parser = build_parser()
    args = parser.parse_args()
    ours = parse_ours(args.ours, list(ops.available()), parser)
    if args.model == "dllm" and args.max_new_tokens < 32:
        parser.error("--max-new-tokens must be at least 32: the dLLM generates whole blocks")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")
    if not 0 <= args.tau <= 1:
        parser.error("--tau must be between 0 and 1")
    if args.capacity < 64:
        parser.error("--capacity must be at least 64")
    problems = PROBLEMS.read_text().splitlines()
    if not 0 <= args.prompt_index < len(problems):
        parser.error(f"--prompt-index must be in [0, {len(problems)})")
    if not torch.cuda.is_available():
        parser.error("this tool needs a CUDA device")
    raise SystemExit(run(args, ours, json.loads(problems[args.prompt_index])))


# ---------------------------------------------------------------------------------------
# Everything below needs torch, the engine and a GPU.
# ---------------------------------------------------------------------------------------


@dataclass
class State:
    """Engine inputs at the start of one pass, including the whole static cache."""

    kind: str
    q_start: int
    ids: object
    window: object
    length: int
    k: object
    v: object


class _Stop(Exception):
    pass


@contextmanager
def backends(ours):
    """Run with exactly the ops in `ours` on our kernels and the rest on PyTorch."""
    from dllm import ops

    saved = ops.available()
    try:
        for name in saved:
            ops.set_backend(name, "ours" if name in ours else "torch")
        yield
    finally:
        for name, backend in saved.items():
            ops.set_backend(name, backend)


def ours_op(name: str):
    """Our CUDA op regardless of the dispatcher's backend setting."""
    import torch

    from dllm.ops import cuda

    cuda.load()
    return getattr(torch.ops.dllm, name)


def restore(engine, state: State) -> None:
    engine.net.k.copy_(state.k)
    engine.net.v.copy_(state.v)
    engine.net.start.fill_(state.q_start)
    engine.ids.copy_(state.ids)
    engine.window.copy_(state.window)


def traced_run(engine, generate, snap_when=None):
    """Run generate() while recording every pass; return (output, records, snapshot).

    A record holds the pass kind, its starting q_start, tokens and window, and what it did
    to the token buffer (and, for a commit, the seed). If snap_when(index, kind) is true at
    the start of a pass, snapshot the engine there and abandon the generation (output None).
    The cache is zeroed first so two runs start from identical state.
    """
    records, snapshot = [], None
    original = engine._run
    engine.net.k.zero_()
    engine.net.v.zero_()

    def traced(key, body):
        nonlocal snapshot
        kind, index = key[0], len(records)
        if snap_when is not None and snap_when(index, kind):
            snapshot = State(
                kind=kind,
                q_start=int(engine.net.start),
                ids=engine.ids.clone(),
                window=engine.window.clone(),
                length=key[1],
                k=engine.net.k.clone(),
                v=engine.net.v.clone(),
            )
            raise _Stop
        record = dict(
            kind=kind,
            q_start=int(engine.net.start),
            ids=engine.ids.tolist(),
            window=engine.window.tolist(),
        )
        status = original(key, body)
        record["ids_after"] = engine.ids.tolist()
        record["seed"] = int(engine.seed[0]) if kind == "commit" else None
        record["status"] = status
        records.append(record)
        return status

    engine._run = traced
    try:
        out = generate()
    except _Stop:
        out = None
    finally:
        engine.__dict__.pop("_run", None)
    return out, records, snapshot


def replay(engine, state: State, ours, tau: float) -> dict:
    """Run one pass from `state` with the given ops on our kernels.

    Goes through the engine's own pass body so the path matches generation, and returns
    the logits, what the pass decided, and per-slot probabilities for a denoise pass.
    """
    import torch

    net, grabbed = engine.net, []
    forward = net.forward

    def spy(*args, **kwargs):
        logits = forward(*args, **kwargs)
        grabbed.append(logits.clone())
        return logits

    with backends(ours):
        restore(engine, state)
        net.forward = spy
        try:
            if state.kind == "denoise":
                engine._denoise(state.length, tau)
            elif state.kind == "commit":
                engine._commit(state.length)
            else:
                engine._ar_step(state.length)
        finally:
            net.__dict__.pop("forward", None)
    logits = grabbed[0]
    out = dict(logits=logits, ids_after=engine.ids.tolist())
    if state.kind == "commit":
        out["seed"] = int(engine.seed[0])
    if state.kind == "denoise":
        confidence, guess = logits.softmax(-1).max(-1)  # bf16 probabilities, as the reference
        rows = (torch.arange(len(logits), device=logits.device) - 1).clamp_min(0)
        out["conf"] = confidence[rows].float().tolist()
        out["guess"] = guess[rows].tolist()
    else:
        top = logits[-1].float().topk(2)
        ulp = 2.0 ** (torch.floor(torch.log2(top.values[0].abs())) - 7)
        out["top2_logit_gap_ulps"] = float((top.values[0] - top.values[1]) / ulp)
    return out


def bf16_ulps(actual, oracle) -> float:
    """Largest distance, in bf16 ulps, from `actual` to the bf16 value nearest the oracle."""
    import torch

    near = oracle.bfloat16().float()
    a = actual.float()
    magnitude = torch.maximum(near.abs(), a.abs()).bfloat16()
    spacing = torch.nextafter(magnitude, torch.full_like(magnitude, torch.inf))
    spacing = (spacing.float() - magnitude.float()).clamp_min(torch.finfo(torch.float32).tiny)
    return float(((a - near).abs() / spacing).max())


def norm_metrics(theirs, expected, theirs_residual, residual, where: str) -> dict:
    import torch

    below = torch.nextafter(expected, torch.full_like(expected, -torch.inf))
    above = torch.nextafter(expected, torch.full_like(expected, torch.inf))
    within = ((theirs >= below) & (theirs <= above)).float().mean()
    return dict(
        where=where,
        within_1ulp=float(within),
        residual_exact=torch.equal(theirs_residual, residual),
    )


def attention_metrics(q, k, v, q_start, block: int, layer: int) -> dict:
    from dllm.ops import reference

    oracle = reference.block_attention(q.float(), k.float(), v.float(), q_start, block)
    stock = reference.block_attention(q, k, v, q_start, block)
    got = ours_op("block_attention")(q, k, v, q_start, block)
    error = float((got.float() - oracle).abs().max())
    stock_error = float((stock.float() - oracle).abs().max())
    return dict(
        layer=layer,
        max_abs_err_vs_fp32=error,
        stock_max_abs_err_vs_fp32=stock_error,
        max_bf16_ulp_vs_fp32=bf16_ulps(got, oracle),
        stock_max_bf16_ulp_vs_fp32=bf16_ulps(stock, oracle),
        contract_ok=error <= ATTENTION_TOL and error <= stock_error,
    )


def layerwise_contract(engine, state: State, ours, packed_qkv: bool) -> dict:
    """Replay one pass layer by layer on stock ops, checking each op in `ours` on the way.

    The stock output feeds the next layer, so each check sees the inputs the op would get
    in a stock run and errors from earlier layers cannot pile up.
    """
    import torch
    import torch.nn.functional as F

    from dllm.ops import reference

    net = engine.net
    model = net.model
    base, eps = model.model, model.config.rms_norm_eps
    restore(engine, state)
    rows = len(engine.ids)
    k_cache, v_cache = net.k[:, :, : state.length], net.v[:, :, : state.length]
    norms, attentions = [], []

    def rms(x, residual, weight, where):
        if "add_rmsnorm" not in ours:
            return reference.add_rmsnorm(x, residual, weight, eps)
        theirs_residual = residual.clone()
        theirs = ours_op("add_rmsnorm")(x, theirs_residual, weight, eps)
        expected = reference.add_rmsnorm(x, residual, weight, eps)
        norms.append(norm_metrics(theirs, expected, theirs_residual, residual, where))
        return expected

    residual, x = base.embed_tokens(engine.ids), None
    for i, layer in enumerate(base.layers):
        norm = rms(x, residual, layer.input_layernorm.weight, f"layer{i}.input")
        a = layer.self_attn
        if packed_qkv:
            projections = (a.q_proj, a.k_proj, a.v_proj)
            weight = torch.cat([p.weight for p in projections])
            bias = None if a.q_proj.bias is None else torch.cat([p.bias for p in projections])
            q, k, v = F.linear(norm, weight, bias).split(
                [p.out_features for p in projections], -1
            )
        else:
            q, k, v = a.q_proj(norm), a.k_proj(norm), a.v_proj(norm)
        q, k, v = (t.reshape(rows, -1, 128) for t in (q, k, v))
        reference.rope_kv_write(q, k, v, k_cache[i], v_cache[i], net.start, net.cos, net.sin)
        if "block_attention" in ours:
            attentions.append(
                attention_metrics(q, k_cache[i], v_cache[i], net.start, net.block_size, i)
            )
        att = reference.block_attention(q, k_cache[i], v_cache[i], net.start, net.block_size)
        norm = rms(
            a.o_proj(att.flatten(1)), residual, layer.post_attention_layernorm.weight,
            f"layer{i}.post",
        )
        x = layer.mlp.down_proj(reference.silu_mul(F.linear(norm, net.gate_up[i])))
    rms(x, residual, base.norm.weight, "final")
    return dict(add_rmsnorm=norms, block_attention=attentions)


def window_rows(state: State) -> list[int]:
    """Logits rows that decide the active window's slots."""
    if state.kind != "denoise":
        return [0]
    lo, hi = state.window.tolist()
    return sorted({max(i - 1, 0) for i in range(lo, hi)})


def stale_invariance(engine, state: State, ours, tau: float) -> dict:
    """The --ours pass must ignore everything past the query rows: NaN equals zeros.

    Runs with length=None, so attention is offered the whole static cache.
    """
    import torch

    end, outs = state.q_start + len(state.ids), {}
    for label, fill in (("zero", 0.0), ("nan", float("nan"))):
        k, v = state.k.clone(), state.v.clone()
        k[:, :, end:], v[:, :, end:] = fill, fill
        outs[label] = replay(engine, replace(state, length=None, k=k, v=v), ours, tau)
    nan, zero = outs["nan"], outs["zero"]
    return dict(
        finite=bool(torch.isfinite(nan["logits"]).all()),
        bitwise_equal=torch.equal(nan["logits"], zero["logits"])
        and nan["ids_after"] == zero["ids_after"],
    )


def describe_divergence(index, stock_rec, ours_rec, stock, theirs, tau: float) -> dict:
    """What flipped at the first differing pass, with both backends' replays on one state."""
    kind = stock_rec["kind"]
    row = dict(first_diff_pass=index, kind=kind, slot=None, replay_reproduces=None)
    if kind == "denoise":
        slots = [
            i for i, (a, b) in enumerate(zip(stock_rec["ids_after"], ours_rec["ids_after"]))
            if a != b
        ]
        slot = slots[0] if slots else None
        row["replay_reproduces"] = stock["ids_after"] != theirs["ids_after"]
        row["tau_bf16"] = tau_bf16(tau)
        if slot is not None:
            row.update(
                slot=slot,
                stock_token=stock_rec["ids_after"][slot],
                ours_token=ours_rec["ids_after"][slot],
                stock_conf=stock["conf"][slot],
                ours_conf=theirs["conf"][slot],
                stock_replay_guess=stock["guess"][slot],
                ours_replay_guess=theirs["guess"][slot],
            )
    else:
        pick = (lambda r: r["seed"]) if kind == "commit" else (lambda r: r["ids_after"][0])
        row["replay_reproduces"] = (
            (stock["logits"][-1].argmax() != theirs["logits"][-1].argmax()).item()
        )
        row.update(
            stock_token=pick(stock_rec),
            ours_token=pick(ours_rec),
            top2_logit_gap_ulps=dict(
                stock=stock["top2_logit_gap_ulps"], ours=theirs["top2_logit_gap_ulps"]
            ),
        )
    return row


def run(args: argparse.Namespace, ours: list[str], problem: dict) -> int:
    import gc

    import torch

    from dllm.engine import Engine
    from dllm.models import load
    from dllm.prompts import gsm8k_prompt_ids
    from dllm.results import ResultWriter

    model, tokenizer = load(args.model, local_only=True)
    ids = gsm8k_prompt_ids(tokenizer, problem["question"], model.device)
    kwargs, dropped = engine_kwargs(
        Engine, mode=args.model, capacity=args.capacity, packed_qkv=args.packed_qkv
    )
    if dropped:
        print(f"warning: this Engine does not accept {dropped}; ignoring them")
    packed_qkv = bool(kwargs.get("packed_qkv"))
    writer = ResultWriter(
        args.out_dir.name,
        {
            "model": args.model,
            "tau": args.tau,
            "ours": ours,
            "prompt_id": problem["id"],
            "prompt_tokens": len(ids),
            "max_new_tokens": args.max_new_tokens,
            "capacity": args.capacity,
            "packed_qkv": packed_qkv,
        },
        root=args.out_dir.parent,
    )
    failures: list[str] = []

    def record(row: dict) -> None:
        writer.write(row)

    def generate(engine):
        if args.model == "dllm":
            return lambda: engine.generate(ids, args.max_new_tokens, args.tau)
        return lambda: engine.ar_generate(ids, args.max_new_tokens)

    print(
        f"model={args.model} prompt={problem['id']} ({len(ids)} tokens) ours={','.join(ours)} "
        f"tau={args.tau} capacity={args.capacity} packed_qkv={packed_qkv}"
    )
    with torch.inference_mode():
        engine = Engine(model, **kwargs, graphs=False)

        # 1. Contract on a live pass.
        with backends(()):
            _, _, state = traced_run(
                engine, generate(engine),
                lambda i, kind: i >= MIN_PASS_INDEX and kind in ("denoise", "ar"),
            )
        if state is None:
            raise SystemExit("The prompt finished in fewer than four passes; pick another.")
        print(
            f"\n[1] live state: {state.kind} pass, q_start={state.q_start}, "
            f"{len(state.ids)} rows, attention length {state.length}"
        )
        if state.q_start == 0:
            print("    warning: nothing is committed yet, so the cache holds no real prefix")
        record(dict(check="state", kind=state.kind, q_start=state.q_start, length=state.length))
        layers = layerwise_contract(engine, state, ours, packed_qkv)
        if layers["add_rmsnorm"]:
            calls = layers["add_rmsnorm"]
            low = min(c["within_1ulp"] for c in calls)
            exact = all(c["residual_exact"] for c in calls)
            ok = exact and low >= NORM_MIN_FRACTION
            print(
                f"    add_rmsnorm: {len(calls)} calls, min within-1-ulp fraction {low:.6f}, "
                f"residual bitwise exact {exact}  -> {'ok' if ok else 'FAIL'}"
            )
            if not ok:
                failures.append("add_rmsnorm contract")
            record(dict(check="layer_add_rmsnorm", calls=len(calls), min_ulp_frac=low,
                        residual_exact=exact, per_call=calls))
        if layers["block_attention"]:
            calls = layers["block_attention"]
            worst = max(calls, key=lambda c: c["max_abs_err_vs_fp32"])
            ulps = max(c["max_bf16_ulp_vs_fp32"] for c in calls)
            strict = all(c["contract_ok"] for c in calls)
            print(
                f"    block_attention: {len(calls)} calls, max abs err vs fp32 "
                f"{worst['max_abs_err_vs_fp32']:.5f} (stock "
                f"{max(c['stock_max_abs_err_vs_fp32'] for c in calls):.5f}), "
                f"max {ulps:.2f} bf16 ulp from the rounded oracle, "
                f"strict test_ops contract on every call: {strict}"
            )
            if not strict:
                print(
                    "    (the strict contract can fail on live activations with large "
                    "magnitude; the ulp column shows whether that is bf16 spacing)"
                )
            record(dict(
                check="layer_block_attention", calls=len(calls),
                max_abs_err_vs_fp32=worst["max_abs_err_vs_fp32"],
                stock_max_abs_err_vs_fp32=max(c["stock_max_abs_err_vs_fp32"] for c in calls),
                max_bf16_ulp_vs_fp32=ulps, contract_ok=strict, per_layer=calls,
            ))
        stock_pass = replay(engine, state, (), args.tau)
        ours_pass = replay(engine, state, ours, args.tau)
        rows = window_rows(state)
        matches = int(
            (stock_pass["logits"][rows].argmax(-1) == ours_pass["logits"][rows].argmax(-1)).sum()
        )
        diff = float((stock_pass["logits"].float() - ours_pass["logits"].float()).abs().max())
        print(
            f"    full pass: logits max abs diff {diff:.4f}, window top-1 agreement "
            f"{matches}/{len(rows)}"
        )
        record(dict(check="full_pass", logits_max_abs_diff=diff,
                    window_top1_matches=matches, window_top1_total=len(rows)))

        # 2. Stale cache slots.
        if "block_attention" in ours:
            stale = stale_invariance(engine, state, ours, args.tau)
            ok = stale["finite"] and stale["bitwise_equal"]
            print(
                f"\n[2] stale cache slots (NaN vs zeros): finite {stale['finite']}, "
                f"bitwise equal {stale['bitwise_equal']}  -> {'ok' if ok else 'FAIL'}"
            )
            if not ok:
                failures.append("stale-slot invariance")
            record(dict(check="stale_slots", **stale))
        else:
            print("\n[2] stale cache slots: skipped (block_attention is not in --ours)")

        # 4. First diverging pass (the eager --ours run doubles as the eager side of 3).
        with backends(()):
            stock_out, stock_recs, _ = traced_run(engine, generate(engine))
        with backends(ours):
            eager_out, ours_recs, _ = traced_run(engine, generate(engine))
            eager_passes = engine.stats.passes
        index = first_divergence(stock_recs, ours_recs)
        print(f"\n[4] stock vs --ours, pass by pass ({len(stock_recs)} / {len(ours_recs)} passes)")
        if index is None:
            print("    identical: every pass made the same decisions")
            record(dict(check="first_diff_pass", first_diff_pass=None,
                        tokens_equal=torch.equal(stock_out, eager_out)))
        elif index >= min(len(stock_recs), len(ours_recs)):
            print(f"    one run ended at pass {index}; pass counts differ")
            record(dict(check="first_diff_pass", first_diff_pass=index, kind="length"))
        else:
            with backends(()):
                _, _, saved = traced_run(engine, generate(engine), lambda i, kind: i == index)
            if saved is None or saved.ids.tolist() != stock_recs[index]["ids"]:
                raise SystemExit("The stock rerun did not reproduce the diverging pass state.")
            stock_replay = replay(engine, saved, (), args.tau)
            ours_replay = replay(engine, saved, ours, args.tau)
            row = describe_divergence(
                index, stock_recs[index], ours_recs[index], stock_replay, ours_replay, args.tau
            )
            print(f"    first differing pass {index} ({row['kind']}):")
            for key, value in row.items():
                if key not in ("first_diff_pass", "kind"):
                    print(f"      {key}: {value}")
            record(dict(check="first_diff_pass", **row))
        del engine
        gc.collect()
        torch.cuda.empty_cache()

        # 3. Eager vs graph, with the same ops.
        graph_engine = Engine(model, **kwargs, graphs=True)
        with backends(ours):
            graph_out = generate(graph_engine)()
        graph_passes = graph_engine.stats.passes
        same = torch.equal(graph_out, eager_out)
        print(
            f"\n[3] eager vs graph with --ours: tokens equal {same}, passes "
            f"{eager_passes} vs {graph_passes}  -> "
            f"{'ok' if same and eager_passes == graph_passes else 'FAIL'}"
        )
        if not (same and eager_passes == graph_passes):
            failures.append("eager vs graph")
        record(dict(check="eager_vs_graph", tokens_equal=same, eager_passes=eager_passes,
                    graph_passes=graph_passes))

    print(f"\nwrote {writer.path}")
    if failures:
        print("FAILED:", ", ".join(failures))
        return 1
    print("tolerance checks passed (see metrics above for ULP/bit-exact notes)")
    return 0


if __name__ == "__main__":
    main()
