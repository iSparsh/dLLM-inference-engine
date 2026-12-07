# Euler RTX 4000 Ada results

Results from the [Euler job kit](../../scripts/euler/README.md). Two of the four benchmark jobs have run. The engine ablation (`bench_engine.sh`) and throughput grid (`bench_grid.sh`) are still outstanding. Both finished runs used commit `11617c9`.

## Correctness suite (`run_tests.sh`, job 145859)

On the RTX 4000 Ada Generation, all 322 tests passed in 247 s. All 27 real-model golden cases were extracted and none were skipped. See [`test_summary.json`](../../results/euler/run_tests/145859/test_summary.json) and the [pytest log](../../results/euler/run_tests/145859/pytest.log).

## Seeded GSM8K subset (`eval_gsm8k_subset.sh --seed 759 --n 50`, job 145777)

This job ran on the 70 W RTX 4000 SFF Ada at τ = 0.9 with a 512-token budget. Accuracy uses [`eval/hand_grades.jsonl`](../../eval/hand_grades.jsonl).

| Setting | Correct | Accuracy (95% Wilson) | Tokens per pass | tok/s |
|---|---:|---|---:|---:|
| dLLM, reference | 29/50 | 58% (44–71%) | 2.05 | 114.6 |
| dLLM, our engine | 28/50 | 56% (42–69%) | 2.15 | 153.2 |
| AR, reference | 36/50 | 72% (58–83%) | 1.00 | 65.2 |
| AR, our engine | 35/50 | 70% (56–81%) | 1.00 | 79.8 |

| Paired comparison | Identical tokens | Only A right / only B right | McNemar p |
|---|---:|---:|---:|
| dLLM ours vs reference | 22/50 | 1 / 2 | 1.000 |
| AR ours vs reference | 24/50 | 1 / 2 | 1.000 |
| dLLM ours vs AR ours | — | 3 / 10 | 0.092 |

These results match the RTX 4060 findings in [accuracy.md](accuracy.md):
- Our engines don't change accuracy.
- Our engines speed up the dLLM by 1.34× (1.31× on the 4060) and AR decoding by 1.22×.
- The dLLM is about 1.9× faster than AR but less accurate. At n = 50 the accuracy gap isn't significant.

The engine runs recorded lower SM clocks (1710–1725 MHz) than the reference runs (2070–2100 MHz).

Reproduce the summary:

```bash
uv run --locked python scripts/euler/summarize_euler.py gsm8k results/euler/eval_gsm8k_subset/145777
```
