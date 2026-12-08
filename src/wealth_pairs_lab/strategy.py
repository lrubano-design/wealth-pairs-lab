"""Cointegration test, hedge ratio, and transparent spread signals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


@dataclass(frozen=True)
class PairModel:
    asset_a: str
    asset_b: str
    intercept: float
    hedge_ratio: float
    spread_mean: float
    spread_std: float
    coint_statistic: float
    p_value: float

    def spread(self, prices: pd.DataFrame) -> pd.Series:
        """Calculate log-price residuals using training-period coefficients."""
        logs = np.log(prices[[self.asset_a, self.asset_b]])
        return logs[self.asset_a] - self.intercept - self.hedge_ratio * logs[self.asset_b]


def fit_pair(prices: pd.DataFrame, asset_a: str, asset_b: str) -> PairModel:
    """Fit OLS log-price relationship and Engle-Granger test on supplied data."""
    pair = prices[[asset_a, asset_b]].dropna()
    if len(pair) < 30 or (pair <= 0).any().any():
        raise ValueError("Need at least 30 valid positive price observations.")

    log_a = np.log(pair[asset_a])
    log_b = np.log(pair[asset_b])
    regression = sm.OLS(log_a, sm.add_constant(log_b)).fit()
    statistic, p_value, _ = coint(log_a, log_b)

    residual = regression.resid
    spread_std = float(residual.std(ddof=1))
    if not np.isfinite(spread_std) or spread_std <= 0:
        raise ValueError("Spread has zero or invalid variance.")

    return PairModel(
        asset_a=asset_a,
        asset_b=asset_b,
        intercept=float(regression.params.iloc[0]),
        hedge_ratio=float(regression.params.iloc[1]),
        spread_mean=float(residual.mean()),
        spread_std=spread_std,
        coint_statistic=float(statistic),
        p_value=float(p_value),
    )


def make_signals(
    model: PairModel,
    prices: pd.DataFrame,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> pd.DataFrame:
    """Create a unit-direction pair position from training-standardized spread.

    +1 means long A / short beta units of B; -1 means short A / long beta
    units of B. Positions are signal states, not dollar-neutral weights.
    """
    if entry_z <= exit_z or exit_z < 0:
        raise ValueError("Require entry_z > exit_z >= 0.")

    spread = model.spread(prices)
    zscore = (spread - model.spread_mean) / model.spread_std
    position = np.zeros(len(zscore), dtype=float)
    state = 0.0

    for i, z in enumerate(zscore.to_numpy()):
        if state == 0 and z >= entry_z:
            state = -1.0
        elif state == 0 and z <= -entry_z:
            state = 1.0
        elif state == 1 and z >= -exit_z:
            state = 0.0
        elif state == -1 and z <= exit_z:
            state = 0.0
        position[i] = state

    return pd.DataFrame({"spread": spread, "zscore": zscore, "position": position})
