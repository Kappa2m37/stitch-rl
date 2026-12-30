import numpy as np
import pytest

from rlproj.eval.stats import interquartile_mean, summarize


def test_summary_and_weighted_iqm():
    result = summarize([1, 2, 3, 4], bootstrap_samples=500, seed=5)
    assert result["mean"] == 2.5 and result["iqm"] == 2.5
    assert result["std"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert result["ci_low"] <= result["mean"] <= result["ci_high"]
    assert result == summarize([1, 2, 3, 4], bootstrap_samples=500, seed=5)
    assert interquartile_mean([0, 0, 9]) == pytest.approx(1.5)


def test_empty_rejected():
    with pytest.raises(ValueError):
        summarize([])
