import pandas as pd
import pytest

from wealth_pairs_lab.metrics import calculate_metrics


def test_metrics_are_finite_for_simple_returns():
    result = calculate_metrics(pd.Series([0.01, -0.005, 0.002, 0.004]))
    assert result["observations"] == 4
    assert result["max_drawdown"] <= 0
    assert result["total_return"] == pytest.approx((1.01 * 0.995 * 1.002 * 1.004) - 1)


def test_metrics_reject_returns_below_minus_one():
    with pytest.raises(ValueError):
        calculate_metrics(pd.Series([0.1, -1.1]))
