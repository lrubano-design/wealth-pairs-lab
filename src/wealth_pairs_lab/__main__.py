"""Command-line entry point for Wealth Pairs Lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .backtest import run_backtest
from .data import download_prices
from .metrics import calculate_metrics
from .plots import save_diagnostic_chart
from .strategy import fit_pair, make_signals
from .wealth_context import due_diligence_notes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an educational pairs-trading research backtest.")
    parser.add_argument("--asset-a", default="KO", help="First ticker (default: KO)")
    parser.add_argument("--asset-b", default="PEP", help="Second ticker (default: PEP)")
    parser.add_argument("--start", default="2018-01-01", help="History start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="Optional exclusive end date (YYYY-MM-DD)")
    parser.add_argument("--entry-z", type=float, default=2.0)
    parser.add_argument("--exit-z", type=float, default=0.5)
    parser.add_argument("--transaction-cost-bps", type=float, default=5.0)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--output-dir", default="outputs")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 0.50 <= args.train_fraction <= 0.90:
        raise SystemExit("--train-fraction must be between 0.50 and 0.90.")

    prices = download_prices(args.asset_a, args.asset_b, args.start, args.end)
    split = int(len(prices) * args.train_fraction)
    train, test = prices.iloc[:split], prices.iloc[split:]
    if len(train) < 30 or len(test) < 20:
        raise SystemExit("Insufficient observations for the selected train/test split.")

    model = fit_pair(train, args.asset_a.upper(), args.asset_b.upper())
    signals = make_signals(model, test, entry_z=args.entry_z, exit_z=args.exit_z)
    results = run_backtest(
        test, signals, model, transaction_cost_bps=args.transaction_cost_bps
    )
    metrics = calculate_metrics(results["net_return"])
    years = len(results) / 252.0
    avg_gross = float(results["held_position"].abs().mean())
    annual_turnover = float(results["turnover"].sum() / years) if years > 0 else 0.0

    summary = {
        "assets": [args.asset_a.upper(), args.asset_b.upper()],
        "training_observations": len(train),
        "test_observations": len(test),
        "training_cointegration_p_value": model.p_value,
        "training_hedge_ratio": model.hedge_ratio,
        "assumptions": {
            "entry_z": args.entry_z,
            "exit_z": args.exit_z,
            "transaction_cost_bps": args.transaction_cost_bps,
            "execution_lag_bars": 1,
            "return_basis": "gross-normalized pair return",
        },
        "metrics": metrics,
        "wealth_management_review_prompts": due_diligence_notes(
            metrics["annualized_volatility"],
            metrics["max_drawdown"],
            avg_gross,
            annual_turnover,
        ),
    }

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "backtest.csv", index_label="date")
    chart_path = save_diagnostic_chart(\n        results, output / "diagnostics.png", entry_z=args.entry_z, exit_z=args.exit_z\n    )
    summary["chart"] = str(chart_path)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
