import numpy as np
import pandas as pd

from wealth_pairs_lab.backtest import run_backtest
from wealth_pairs_lab.strategy import PairModel


def test_backtest_lags_positions_and_charges_turnover_costs():
    index = pd.date_range("2024-01-01", periods=4, freq="D")
    prices = pd.DataFrame(
        {"A": [100.0, 110.0, 121.0, 121.0], "B": [100.0, 100.0, 100.0, 100.0]},
        index=index,
    )
    signals = pd.DataFrame({"position": [1.0, 1.0, 0.0, 0.0]}, index=index)
    model = PairModel("A", "B", 0.0, 1.0, 0.0, 1.0, -3.0, 0.01)

    result = run_backtest(prices, signals, model, transaction_cost_bps=10.0)

    assert result["held_position"].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert result["net_return"].iloc[0] == 0.0
    assert result["net_return"].iloc[1] > 0.0
    assert result["transaction_cost"].iloc[1] == 0.0
    assert result["transaction_cost"].iloc[3] > 0.0
    assert np.isfinite(result["equity_curve"]).all()
