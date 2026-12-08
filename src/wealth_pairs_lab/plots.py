"""Publication-style diagnostic charts for the out-of-sample backtest."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_diagnostic_chart(
    results: pd.DataFrame,
    output_path: str | Path,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> Path:
    """Save equity, spread z-score, and drawdown panels to a PNG file."""
    required = {"equity_curve", "zscore"}
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Backtest results missing chart fields: {sorted(missing)}")
    if results.empty:
        raise ValueError("Cannot chart an empty backtest.")

    equity = results["equity_curve"].astype(float)
    drawdown = equity / equity.cummax() - 1.0
    dates = pd.to_datetime(results.index)

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 10), sharex=True,
        gridspec_kw={"height_ratios": [2, 1.5, 1]},
    )
    fig.suptitle("Wealth Pairs Lab | Out-of-Sample Diagnostics", fontsize=16, y=0.99)

    axes[0].plot(dates, equity, label="Pairs strategy", linewidth=2)
    axes[0].axhline(1.0, linestyle="--", linewidth=1, label="Starting value")
    axes[0].set_ylabel("Growth of $1")
    axes[0].set_title("Cumulative strategy performance")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(dates, results["zscore"], linewidth=1.2, label="Spread z-score")
    axes[1].axhline(entry_z, linestyle="--", linewidth=1, label="Entry threshold")
    axes[1].axhline(-entry_z, linestyle="--", linewidth=1)
    axes[1].axhline(exit_z, linestyle=":", linewidth=1, label="Exit band")
    axes[1].axhline(-exit_z, linestyle=":", linewidth=1)
    axes[1].axhline(0.0, linewidth=0.8)
    axes[1].set_ylabel("Z-score")
    axes[1].set_title("Mean-reversion signal diagnostic")
    axes[1].legend(loc="best", ncol=2)
    axes[1].grid(True, alpha=0.25)

    axes[2].fill_between(dates, drawdown, 0.0, alpha=0.3)
    axes[2].plot(dates, drawdown, linewidth=1)
    axes[2].set_ylabel("Drawdown")
    axes[2].set_title("Peak-to-trough decline")
    axes[2].grid(True, alpha=0.25)

    axes[-1].set_xlabel("Date")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path
