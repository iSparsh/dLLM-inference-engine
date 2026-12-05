# Accuracy and Decoding Analysis

## Summary

On GSM8K-100, the dLLM solves 65% of problems at τ = 1.0 and the AR baseline solves 79% (McNemar p = 0.016). Lowering τ from 1.0 to 0.8 reduces time per problem from 3.35 s to 1.42 s with no significant change in accuracy (65% vs 63%, p = 0.77); below τ = 0.8, accuracy drops. With PyTorch ops, our engine reproduces the reference decoder's dLLM output exactly, and our kernels do not change accuracy significantly.

## Setup

- **Dataset.** 100 GSM8K test problems sampled with seed 759 (`eval/gsm8k_100.jsonl`). Every setting uses the same problems, so all comparisons are paired.
- **Models.** Fast-dLLM v2 1.5B (block 32, sub-block 8) and Qwen2.5-1.5B-Instruct with greedy decoding. Both run through `dllm/reference_decode.py` at batch size 1, with a 512-token budget and the same prompt.
- **Grading.** The automatic grader takes the first number after `####`, or the last number when there is no marker. We read the answers most likely to be misgraded and corrected 12 (`eval/hand_grades.jsonl`). Eleven were correct answers marked wrong because the answer appeared in a final sentence, before the marker, or in place of the marker. One was a looping answer marked correct. All results below use the corrected grades.
- **Metrics.** Accuracy with 95% Wilson intervals; McNemar's exact test on the problems two settings disagree on; wall-clock time per problem after one untimed warm-up.
- **Hardware.** NVIDIA RTX 4000 Ada on Euler. Euler assigns the slower RTX 4000 SFF Ada under the same Slurm label, so we reran every job that landed on it. `eval/analyze.py` produces the tables and figures from `results/gsm8k/`.

## Accuracy by threshold

| Setting | Accuracy (95% interval) | Passes per problem | Tokens per pass | Seconds per problem | Only setting right / only AR right | McNemar p vs AR |
|---|---|---|---|---|---|---|
| AR | 79% (70–86) | 245 | 1.00 | 3.37 | | |
| dLLM τ = 1.0 | 65% (55–74) | 219 | 1.00 | 3.35 | 8 / 22 | 0.016 |
| dLLM τ = 0.95 | 60% (50–69) | 117 | 1.84 | 1.84 | 5 / 24 | < 0.001 |
| dLLM τ = 0.9 | 61% (51–70) | 104 | 2.06 | 1.63 | 6 / 24 | 0.001 |
| dLLM τ = 0.8 | 63% (53–72) | 89 | 2.39 | 1.42 | 6 / 22 | 0.004 |
| dLLM τ = 0.7 | 55% (45–64) | 78 | 2.74 | 1.25 | 5 / 29 | < 0.001 |
| dLLM τ = 0.5 | 40% (31–50) | 65 | 3.30 | 1.03 | 3 / 42 | < 0.001 |

AR is more accurate than the dLLM at every threshold, by 14 to 39 points (p ≤ 0.016). The gap is present at τ = 1.0, where the dLLM also commits one token per pass, so it reflects the model rather than parallel decoding.

## Speed–accuracy trade-off

![Accuracy vs. time per problem](speed-vs-accuracy.png)

*Figure 1. Accuracy and time per problem for each threshold and for AR, with the reference decoder. Each point covers 100 problems; 95% intervals are about ±10 points.*

Between τ = 1.0 and τ = 0.8, time per problem falls from 3.35 s to 1.42 s, and accuracy changes from 65% to 63% (5 vs 7 discordant problems, p = 0.77). At τ = 0.7, accuracy falls to 55%: relative to τ = 1.0, 13 problems are lost and 3 gained (p = 0.021).

Time per problem follows the number of passes. In the reference decoder a dLLM pass costs 15.3–15.9 ms and an AR pass 13.8 ms, so the speedup at τ = 0.8 comes from committing 2.4 tokens per pass. τ = 0.8 also needs 14% fewer passes than the paper's default of τ = 0.9, at similar accuracy (63% vs 61%).

## Hit rates for P2 and P3

We measured hit rates from per-pass traces of 30 problems (`docs/report/hit-rates.md`). P2 depends on guessing the next block's first token; the guess is correct in 92.6% of commit passes at τ = 0.9 and 91.7% at τ = 0.7, against a 70% threshold. P3 depends on predicting the next pass's commits; the best rule is exactly right in 47.3% of passes at τ = 0.9 and 35.5% at τ = 0.7, against a 40% threshold. We recommend P2 at both thresholds and P3, with the single-slot rule, only at τ = 0.9.

## P4 commit rules

| Rule added to τ = 0.9 | Accuracy | Passes per problem | Only rule right / only τ = 0.9 right | McNemar p |
|---|---|---|---|---|
| None | 61% | 104 | | |
| Look-ahead > 0.98 | 62% | 99 (−5%) | 3 / 2 | 1.000 |
| Look-ahead > 0.9 | 62% | 89 (−14%) | 5 / 4 | 1.000 |
| Stable guess > 0.8 | 65% | 94 (−10%) | 5 / 1 | 0.219 |
| Stable guess > 0.5 | 45% | 76 (−27%) | 5 / 21 | 0.002 |

![Commit rules vs. lowering τ](commit-rules.png)

*Figure 2. Each commit rule, added to τ = 0.9, against the plain-threshold results from Figure 1.*

*Look-ahead* also commits slots beyond the current 8-slot window whose confidence exceeds a second threshold. *Stable guess* also commits window slots whose guess matches the previous pass's guess with confidence above a lower threshold. Three rules reduce passes by 5–14% with no significant change in accuracy; stable guess > 0.5 reduces passes by 27% and loses 16 points. Lowering τ gives the same reduction without a new code path: look-ahead > 0.9 and plain τ = 0.8 both need 89 passes per problem, at 62% and 63%. We therefore do not recommend the P4 rules.

## Engine accuracy check

We reran AR and τ = 0.9 through our engine (`slice/engine` at `3dbfa05`: static KV cache, one CUDA Graph per pass), once with PyTorch ops and once with our three finished kernels (`select_commit`, `add_rmsnorm`, `silu_mul`). `eval/engine_check.py` compares each problem's token IDs, including the stop token, with the reference run of the same setting.

| Setting | Our kernels | Identical token IDs | Accuracy, reference → engine | Only engine right / only reference right | McNemar p | Seconds per problem, reference → engine |
|---|---|---|---|---|---|---|
| dLLM τ = 0.9 | none | 100 of 100 | 61% → 61% | 0 / 0 | 1.000 | 1.63 → 1.42 |
| dLLM τ = 0.9 | all three | 42 of 100 | 61% → 58% | 1 / 4 | 0.375 | 1.63 → 1.34 |
| AR | none | 47 of 100 | 79% → 80% | 2 / 1 | 1.000 | 3.37 → 2.99 |
| AR | all three | 41 of 100 | 79% → 80% | 2 / 1 | 1.000 | 3.37 → 2.80 |

With PyTorch ops, the engine's dLLM output is identical to the reference: the same tokens and pass counts on all 100 problems. AR output differs on 53 problems because the engine computes attention with a different kernel from the reference's cached decode, and the two round differently in bf16. Each divergence begins at a near-tie: the logits of the two candidate tokens differ by at most 2 bf16 steps, and one of them is the top token (`eval/tie_check.py`).

Our kernels also round some bf16 values differently from PyTorch, which changes 58 of the dLLM outputs. The accuracy differences are not significant: at τ = 0.9, 1 problem is gained and 4 lost (p = 0.38); for AR, 2 are gained and 1 lost (p = 1.0).

## Limitations

- **Sample size.** A single accuracy has a 95% interval of about ±10 points, so our claims rest on paired comparisons.
- **Grading.** AR uses the `####` marker in 23 of 100 answers and the dLLM in 49–61, so the grader often falls back to the last number. In every run we read each answer graded wrong that contains the gold number and each answer graded right that ends without an answer phrase; all other answers keep the automatic grade. When a boxed number and the number after `####` disagree, we use the number after the marker.
- **Timing.** Times come from the reference decoder, where framework overhead dominates each pass. They rank the settings; the engine's times will replace them in the final grid.
