"""Portfolio and wealth-management due-diligence context (not advice)."""

from __future__ import annotations


def due_diligence_notes(
    annualized_volatility: float,
    max_drawdown: float,
    average_gross_exposure: float,
    annual_turnover: float,
) -> list[str]:
    """Return generic review prompts based on simulated strategy characteristics."""
    notes = [
        "Assess whether the strategy diversifies or duplicates existing portfolio exposures.",
        "Review liquidity, short-borrow availability, financing, taxes, and operational constraints.",
        "Stress-test correlation breakdowns, parameter sensitivity, and higher transaction costs.",
        "Evaluate the strategy only within the investor's full objectives, horizon, and risk capacity.",
    ]
    if annualized_volatility > 0.20:
        notes.append("Elevated simulated volatility: examine sizing and portfolio-level risk contribution.")
    if max_drawdown < -0.15:
        notes.append("Material historical drawdown: assess loss tolerance and recovery-period implications.")
    if average_gross_exposure > 0.80:
        notes.append("High average gross exposure: examine leverage, collateral, and liquidity needs.")
    if annual_turnover > 20:
        notes.append("High annualized turnover: test realistic execution costs and tax impact.")
    return notes
