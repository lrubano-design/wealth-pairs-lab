"""Performance statistics for a daily strategy return series."""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_metrics(returns: pd.Series, periods_per_year: int = 252) -> dict[str, float]:
    """Calculate common historical performance and risk statistics."""
    values = pd.Series(returns, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        raise ValueError("At least one finite return observation is required.")
    if (values < -1).any():
        raise ValueError("Returns cannot be below -100%.")

    equity = (1.0 + values).cumprod()
    years = len(values) / periods_per_year
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
    volatility = float(values.std(ddof=1) * np.sqrt(periods_per_year)) if len(values) > 1 else 0.0
    daily_std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    sharpe = float(values.mean() / daily_std * np.sqrt(periods_per_year)) if daily_std > 0 else 0.0
    drawdown = equity / equity.cummax() - 1.0

    return {
        "total_return": float(equity.iloc[-1] - 1.0),
        "cagr": cagr,
        "annualized_volatility": volatility,
        "sharpe_zero_rf": sharpe,
        "max_drawdown": float(drawdown.min()),
        "positive_day_rate": float((values > 0).mean()),
        "observations": float(len(values)),
    }
