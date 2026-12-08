# Wealth Pairs Lab

**A reproducible quantitative research project connecting statistical arbitrage with portfolio risk and wealth-management oversight.**

Wealth Pairs Lab studies whether two historically related assets exhibit a mean-reverting price relationship, tests a transparent long/short research strategy, and translates its results into portfolio-level risk context.

> **Research and education only.** This project uses historical data and simulated backtests. It is not investment advice, does not place trades, and does not model a client's full financial circumstances.

## What it demonstrates

- Historical market-data retrieval and cleaning
- Engle–Granger cointegration testing
- OLS hedge-ratio estimation and spread z-scores
- A rules-based pairs signal with explicit position lag
- Transaction-cost-aware backtesting
- Performance and drawdown metrics\n- Automated PNG diagnostics: cumulative returns, spread z-score thresholds, and drawdown
- Portfolio concentration, exposure, and due-diligence discussion
- Automated tests and a reproducible command-line workflow

## Research workflow

1. Download adjusted historical prices for a candidate pair.
2. Split observations chronologically into training and test samples.
3. Estimate the hedge ratio and test cointegration on training data only.
4. Generate mean-reversion signals from the training spread distribution.
5. Apply signals with a one-observation execution lag.
6. Evaluate the held-out sample with transaction-cost assumptions.
7. Review returns alongside drawdown, volatility, turnover, and portfolio context.

## Quick start

Python 3.10+ is recommended.

```bash
git clone https://github.com/lrubano-design/wealth-pairs-lab.git
cd wealth-pairs-lab
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m wealth_pairs_lab --asset-a KO --asset-b PEP --start 2018-01-01
```

The command writes a JSON summary, CSV backtest output, and `outputs/diagnostics.png`. The chart contains three out-of-sample panels: cumulative strategy performance, the spread z-score with configured entry/exit thresholds, and peak-to-trough drawdown. Market data is retrieved from Yahoo Finance via yfinance; availability and historical values can change.\n\nThe PNG is generated from the actual held-out backtest data each time the command runs; the repository does not include fabricated sample performance.

## Strategy overview

Let the log prices be \(\log(P^A_t)\) and \(\log(P^B_t)\). On the training sample, estimate:

\[
\log(P^A_t) = \alpha + \beta\log(P^B_t) + \epsilon_t
\]

The residual \(\epsilon_t\) is the candidate spread. Standardize it using the training-sample mean and standard deviation:

\[
z_t = \frac{\epsilon_t - \mu_{train}}{\sigma_{train}}
\]

The illustrative strategy enters when the spread moves beyond an entry threshold and exits as it reverts toward zero. The position is shifted by one bar before returns are applied to avoid same-bar look-ahead execution.

This is a simplified research model, not a production execution engine. The hedge ratio is fixed from the training period; financing, borrow availability, dividends beyond adjusted-price treatment, market impact, taxes, and short-sale constraints are not fully modeled.

## Wealth-management connection

A statistically attractive pair is not automatically appropriate for a client portfolio. The `wealth_context` module frames results using questions a wealth manager or investment committee should ask:

- Does the strategy diversify existing equity and sector exposures?
- How large are gross and net exposures during stressed periods?
- What drawdown could a client reasonably tolerate?
- How sensitive are results to transaction costs and parameter choices?
- Are liquidity, short borrow, tax, and operational constraints understood?
- Is the strategy being evaluated against the client's goals, time horizon, and overall allocation?

The project intentionally presents these as due-diligence considerations rather than individualized recommendations.

## Project structure

```text
wealth-pairs-lab/
├── README.md
├── pyproject.toml
├── src/wealth_pairs_lab/
│   ├── __init__.py
│   ├── __main__.py
│   ├── backtest.py
│   ├── data.py
│   ├── metrics.py
│   ├── strategy.py
│   └── wealth_context.py
└── tests/
    ├── test_metrics.py
    └── test_strategy.py
```

## Reproducibility and limitations

- The train/test split is chronological, not randomized.
- Model parameters are estimated on training data and then carried forward.
- Signals are shifted before applying returns.
- Transaction costs are configurable and charged on changes in position.
- Historical relationships can break; cointegration tests have limited power and are sensitive to sample selection.
- Backtests are hypothetical and may differ materially from live results.

## Resume-ready description

**Wealth Pairs Lab | Python, pandas, NumPy, statsmodels, yfinance**
- Built a quantitative research pipeline to test cointegration between asset pairs and evaluate mean-reversion signals using a chronological out-of-sample backtest.
- Implemented hedge-ratio estimation, spread normalization, lagged signal execution, transaction-cost modeling, and portfolio performance metrics.
- Connected strategy-level results to wealth-management due diligence through drawdown, exposure, concentration, liquidity, and suitability considerations.

Only list tools, results, and validation steps you have personally reviewed and can explain in an interview.
