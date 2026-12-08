import numpy as np
import pandas as pd

from wealth_pairs_lab.strategy import PairModel, make_signals


def test_signal_state_enters_and_exits():
    index = pd.date_range("2020-01-01", periods=5, freq="D")
    z = np.array([0.0, -2.2, -0.2, 2.3, 0.1])
    spread = pd.Series(z * 0.5, index=index)
    prices = pd.DataFrame({"A": np.exp(spread), "B": np.ones(5)}, index=index)
    model = PairModel("A", "B", 0.0, 0.0, 0.0, 0.5, -3.0, 0.01)

    result = make_signals(model, prices, entry_z=2.0, exit_z=0.5)
    assert result["position"].tolist() == [0.0, 1.0, 0.0, -1.0, 0.0]


def test_entry_must_exceed_exit():
    index = pd.date_range("2020-01-01", periods=2, freq="D")
    prices = pd.DataFrame({"A": [100, 101], "B": [100, 99]}, index=index)
    model = PairModel("A", "B", 0.0, 1.0, 0.0, 0.1, -3.0, 0.01)
    try:
        make_signals(model, prices, entry_z=0.5, exit_z=1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected invalid thresholds to raise ValueError")
