import pytest

from eval.hit_rates import summarize


def test_summarize_rejects_traces_too_short_to_measure() -> None:
    single_block_generation = [
        {
            "kind": "denoise",
            "block": 0,
            "window": [0, 8],
            "committed": [[0, 5, 0.95]],
            "guesses": [],
        },
        {"kind": "commit", "block": 0, "t0_guess": 7, "t0_actual": 7},
    ]

    with pytest.raises(ValueError, match="too short for hit rates"):
        summarize(0.9, [single_block_generation], doubled_pass_extra_cost=0.022)


def test_summarize_applies_p3_cost_only_on_applicable_fraction() -> None:
    two_block_generation = [
        {
            "kind": "denoise",
            "block": 0,
            "window": [0, 8],
            "committed": [[0, 10, 0.95]],
            "guesses": [[1, 11, 0.85], [2, 12, 0.40]],
        },
        {
            "kind": "denoise",
            "block": 0,
            "window": [0, 8],
            "committed": [[1, 11, 0.92]],
            "guesses": [[2, 12, 0.60]],
        },
        {"kind": "commit", "block": 0, "t0_guess": 20, "t0_actual": 20},
        {
            "kind": "denoise",
            "block": 1,
            "window": [0, 8],
            "committed": [[1, 31, 0.99]],
            "guesses": [],
        },
        {"kind": "commit", "block": 1, "t0_guess": 99, "t0_actual": None},
    ]
    summary = summarize(0.9, [two_block_generation], doubled_pass_extra_cost=0.10)
    assert summary["passes"] == 5
    assert summary["p2_hit_rate"] == pytest.approx(1.0)
    assert summary["p3_applicable_fraction"] == pytest.approx(1 / 5)
    rule = summary["p3_rules"]["most confident slot only"]
    assert rule["hit_rate"] == pytest.approx(1.0)
    assert rule["expected_speedup"] == pytest.approx((1 + 1.0 * 0.2) / (1 + 0.2 * 0.10))
