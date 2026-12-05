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
