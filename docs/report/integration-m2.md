# M2 integration on the RTX 4060 Laptop

The M2 integration port combines the stage-1 engine, Ayesha's GSM8K harness and paired analysis, Sadman's M2 selection and fused ops, and Munasib's K2 v3 split-K attention and RoPE/KV-write kernels. The harness runs either the reference decoder or the graph-captured driver, records the active op backends and clocks, and saves generated token IDs through EOS. The driver uses PyTorch attention on prefill (`stock_attention=True`) and the selected backend during decode, so either model can prefill arbitrary prompt lengths while K2 serves decode passes.

## Method

Batch one, BF16, first ten fixed GSM8K-100 problems, 512-token budget, and τ = 0.9 for the dLLM. Each configuration ran in a fresh process on the same RTX 4060 Laptop GPU, on AC in the `performance` power profile, with CUDA toolkit 13.5 and the locked PyTorch `2.14.1+cu130` environment. The harness captured graphs and ran one untimed warm-up problem before timing. Per-problem wall time includes prefill; pass counts exclude prefill. The timing values below divide summed wall time by total decode passes, and throughput divides total generated tokens by summed wall time. All eight runs recorded uniform GPU clocks of `2520 MHz` SM and `8001 MHz` memory in their metadata sidecars.

```bash
uv sync --locked
tools/fetch_golden.sh
CUDA_HOME=/opt/cuda uv run --locked pytest -q -rs
CUDA_HOME=/opt/cuda DLLM_OURS=rope_kv_write,select_commit,silu_mul uv run --locked pytest -q -rs tests/test_engine.py
CUDA_HOME=/opt/cuda DLLM_OURS=block_attention uv run --locked pytest -q -rs tests/test_engine.py -k test_ar_parity

# Repeat with --model ar for the AR comparisons.
CUDA_HOME=/opt/cuda uv run --locked python eval/gsm8k.py --model dllm --engine reference --tau 0.9 --limit 10 --out results/integration-m2
CUDA_HOME=/opt/cuda uv run --locked python eval/gsm8k.py --model dllm --engine ours --tau 0.9 --limit 10 --out results/integration-m2
CUDA_HOME=/opt/cuda uv run --locked python eval/gsm8k.py --model dllm --engine ours --ours block_attention --tau 0.9 --limit 10 --out results/integration-m2
CUDA_HOME=/opt/cuda uv run --locked python eval/gsm8k.py --model dllm --engine ours --ours select_commit,silu_mul,rope_kv_write --tau 0.9 --limit 10 --out results/integration-m2
CUDA_HOME=/opt/cuda uv run --locked python eval/gsm8k.py --model dllm --engine ours --ours select_commit,silu_mul,rope_kv_write,block_attention --tau 0.9 --limit 10 --out results/integration-m2
uv run --locked python eval/analyze.py --compare-engine REFERENCE_META ENGINE_META
```

## Matched runs

The rows below were generated from commit `59d1cdb`. Token sequences and grades are compared against the matched reference run for the same model (McNemar p = 1.000 across all comparisons on this 10-problem sample).

| Model | Run | Exact tokens | Correct | Changed grades | Passes | Tokens | Total seconds | ms/pass | tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dLLM | [Reference](../../results/integration-m2/adc262a13e934eb498b48233bf8efc0c.jsonl) | 10/10 | 8/10 | 0 | 908 | 1885 | 16.33 | 17.99 | 115.43 |
| dLLM | [Stock](../../results/integration-m2/4414e8f340b047bdab5597a90287f76f.jsonl) | 10/10 | 8/10 | 0 | 908 | 1885 | 15.53 | 17.11 | 121.36 |
| dLLM | [K2 v3](../../results/integration-m2/f1b35d4436ca4aa1977e5103cb38c983.jsonl) | 6/10 | 7/10 | 1 | 934 | 1869 | 15.28 | 16.36 | 122.33 |
| dLLM | [K1 + SiLU + RoPE](../../results/integration-m2/6dfc69902993486aaa2c216e8beb4b0c.jsonl) | 10/10 | 8/10 | 0 | 908 | 1885 | 14.69 | 16.18 | 128.30 |
| dLLM | [K1 + SiLU + RoPE + K2 v3](../../results/integration-m2/4c27281baa22438a8c000c815d43b2f9.jsonl) | 6/10 | 7/10 | 1 | 934 | 1869 | 14.39 | 15.41 | 129.87 |
| AR | [Reference](../../results/integration-m2/bdd824521cf747919c61cc2cdd815e2d.jsonl) | 10/10 | 5/10 | 0 | 2566 | 2576 | 40.14 | 15.64 | 64.17 |
| AR | [Stock](../../results/integration-m2/eacde464c6ba4d8a9e5d6ace657066d7.jsonl) | 8/10 | 4/10 | 1 | 2467 | 2477 | 37.65 | 15.26 | 65.80 |
| AR | [K2 v3](../../results/integration-m2/3fb42d1a197b4a77a2b1b958e732794c.jsonl) | 5/10 | 5/10 | 0 | 2439 | 2449 | 34.62 | 14.19 | 70.74 |

Unlike the earlier K2 v1 integration probe on `integration/m2-local` (`abea184`, where K2 v1 slowed dLLM from 17.03 to 20.83 ms/pass), K2 v3 improves both dLLM and AR pass latency on this 10-problem sample: dLLM drops from 17.11 ms/pass (Stock) to 16.36 ms/pass with K2 v3 alone, and from 16.18 to 15.41 ms/pass when added on top of K1 + SiLU + RoPE (`129.87 tok/s`). AR improves from 15.26 ms/pass (Stock) to 14.19 ms/pass (`70.74 tok/s`).

With the exact-parity CUDA ops (`rope_kv_write,select_commit,silu_mul`), the engine reproduces all 10/10 dLLM token sequences and grades identically (`908` passes, `1885` tokens). Enabling `block_attention` (K2 v3) changes 4/10 dLLM token sequences (`gsm8k-0017`, `gsm8k-0052`, `gsm8k-0054`, `gsm8k-0092`) and flips `gsm8k-0052` from correct to wrong (McNemar p = 1.000). On AR, Stock diverges on 2/10 prompts (`gsm8k-0052`, `gsm8k-0102`) with 1 changed grade, and K2 v3 diverges on 5/10 prompts with 5/10 correct (0 changed grades vs reference). Full 100-problem GSM8K paired comparisons are needed in G2/G4 to measure task accuracy with statistical power.

## Correctness checks

On `integration/m2-port` (`59d1cdb`), the full test suite passed with `148 passed, 0 skipped`, including all 27 golden op cases and all random/boundary op tests across all five CUDA kernels. Running the engine parity suite with `DLLM_OURS=rope_kv_write,select_commit,silu_mul` passed `16/16` tests (`15/15` dLLM prompts × thresholds plus `test_ar_parity`), and `DLLM_OURS=block_attention` passed `test_ar_parity`.

For custom kernels that accumulate in a different order than PyTorch (such as `block_attention` and `add_rmsnorm`), verify correctness in three layers rather than requiring bit-identical multi-block generation:

1. **Numerical contract on identical inputs:** pass random, boundary, and golden inputs to `tests/test_ops.py` (`block_attention` within `0.02` max abs diff of the FP32 oracle and no worse than stock BF16 PyTorch; `add_rmsnorm` within 1 BF16 ulp on ≥ 99.9% of elements).
2. **Same-state replay probe on first divergence:** inspect the earliest pass where a custom kernel diverges from the stock driver, replay that pass with identical starting tokens and KV cache, and check whether the divergence comes from a threshold crossing (`p` vs BF16-rounded τ) or near-tied logits rather than stale cache reads or graph aliasing.
3. **Matched GSM8K token and paired grade agreement:** run `eval/gsm8k.py` followed by `eval/analyze.py --compare-engine` (per pair) or `eval/engine_check.py` (whole results folder).

In the earlier K2 v1 same-state probe on `integration/m2-local` (`abea184`, `tests/test_engine.py -k 'short20 and 0.9'`), the first differing dLLM decision occurred at pass 35 in window `[24, 32)` where both backends guessed token `1372` for slot `24`, with PyTorch confidence `0.8984375` (equal to BF16-rounded τ = 0.9) and K2 confidence `0.90625` (`0.91015625` on exact replayed cache state). That probe also confirmed eager/graph consistency for each backend, insensitivity to values in stale cache slots, and observed two large-magnitude activations where the FP32 oracle differed by > 0.02 from its nearest BF16 representable value (e.g., `-8.25` vs `-8.2189` FP32), showing that live-activation tolerance checks must account for BF16 ULP spacing.

## Next steps (G2)

- **G2 integration & waterfall:** Drop the 256-token length buckets when `block_attention` is on (`ours`), verify `add_rmsnorm` step-level contract + full GSM8K-100 grade agreement alongside `block_attention`, evaluate packed QKV projection, and collect the full ablation waterfall and K2 v3 context-length sweep on the 4060.
- **Accuracy & cross-GPU:** Re-run full 100-problem paired GSM8K checks on Euler (and 4060) once the final G2 backend mix is locked, reporting token-ID agreement and McNemar tests via `eval/engine_check.py` and `eval/analyze.py`.
