"""Lagged, transaction-cost-aware historical simulation."""

from __future__ import annotations

import pandas as pd

from .strategy import PairModel


def run_backtest(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    model: PairModel,
    transaction_cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Backtest a beta-weighted, gross-normalized pair with one-bar lag.

    Returns are expressed as a fraction of gross deployed notional. This
    simplified proxy excludes financing, borrow fees, market impact and taxes.
    """
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps cannot be negative.")

    aligned = prices[[model.asset_a, model.asset_b]].join(
        signals[["position", "spread", "zscore"]], how="inner"
    ).dropna()
    if aligned.empty:
        raise ValueError("Prices and signals have no overlapping observations.")

    asset_returns = aligned[[model.asset_a, model.asset_b]].pct_change().fillna(0.0)
    beta = model.hedge_ratio
    gross = 1.0 + abs(beta)
    weight_a = 1.0 / gross
    weight_b = abs(beta) / gross

    # Position observed at t is applied to the next return interval.
    held_position = aligned["position"].shift(1).fillna(0.0)
    pair_return = held_position * (
        weight_a * asset_returns[model.asset_a]
        - (1.0 if beta >= 0 else -1.0) * weight_b * asset_returns[model.asset_b]
    )

    turnover = held_position.diff().abs()
    turnover.iloc[0] = abs(held_position.iloc[0])
    cost_rate = transaction_cost_bps / 10_000.0
    costs = turnover * cost_rate
    net_return = pair_return - costs

    result = pd.DataFrame(index=aligned.index)
    result["asset_a_return"] = asset_returns[model.asset_a]
    result["asset_b_return"] = asset_returns[model.asset_b]
    result["spread"] = aligned["spread"]
    result["zscore"] = aligned["zscore"]
    result["signal_position"] = aligned["position"]
    result["held_position"] = held_position
    result["gross_return"] = pair_return
    result["turnover"] = turnover
    result["transaction_cost"] = costs
    result["net_return"] = net_return
    result["equity_curve"] = (1.0 + net_return).cumprod()
    return result
