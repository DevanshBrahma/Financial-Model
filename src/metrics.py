import numpy as np


def compute_metrics(equity_curve, risk_free_rate: float = 0.0):
    """Compute ROI, annualized Sharpe ratio, and max drawdown."""
    if equity_curve is None or len(equity_curve) == 0:
        return {"ROI": 0.0, "Sharpe": 0.0, "Max_Drawdown": 0.0}

    returns = equity_curve.pct_change().dropna()
    roi = float(equity_curve.iloc[-1] - 1)

    if len(returns) >= 2:
        excess = returns - (risk_free_rate / 252.0)
        std = float(excess.std())
        sharpe = float(np.sqrt(252) * (excess.mean() / std)) if np.isfinite(std) and std > 0 else 0.0
    else:
        sharpe = 0.0

    running_max = equity_curve.cummax().replace(0, np.nan)
    drawdown = (equity_curve / running_max) - 1
    max_drawdown = float(drawdown.min()) if drawdown.notna().any() else 0.0

    return {"ROI": roi, "Sharpe": sharpe, "Max_Drawdown": max_drawdown}

