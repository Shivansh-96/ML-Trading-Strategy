"""Adjusted close data and end-of-day portfolio accounting."""
from pathlib import Path
import json
import time
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


def history(symbol, directory):
    path = Path(directory) / f"{symbol}.csv"
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        url = (f"https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
               "?period1=1420070400&period2=1767225600&interval=1d")
        for attempt in range(3):
            try:
                with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as response:
                    data = json.load(response)["chart"]["result"][0]
                break
            except (OSError, ValueError, TypeError, KeyError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        dates = pd.to_datetime(data["timestamp"], unit="s").normalize()
        indicators = data["indicators"]
        pd.DataFrame({"close": indicators["adjclose"][0]["adjclose"],
                      "volume": indicators["quote"][0]["volume"]}, index=dates).to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True).loc["2015":"2025"]


def market(symbols, directory="data"):
    frames = {s: history(s, directory) for s in ["SPY", *symbols]}
    index = frames["SPY"].index
    if (not index.is_monotonic_increasing or not index.is_unique or
            len(index) != 2766 or index[-1] != pd.Timestamp("2025-12-31")):
        raise ValueError("Check the cached SPY calendar for 2015–2025")
    prices, volume = [pd.DataFrame({s: d[field] for s, d in frames.items()}, index=index)
                      for field in ("close", "volume")]
    if not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        raise ValueError("Incomplete prices on the SPY calendar. Check cached CSVs.")
    return prices, volume


def ledger(prices, signals, fee, lag=1, rebalance=None):
    """Target at t executes at close t+lag. Record P&L on the day earned."""
    if lag < 1:
        raise ValueError("Execution must follow the signal")
    weights = signals.reindex(prices.index, fill_value=0.).shift(lag, fill_value=0.).loc["2020":].copy()
    if (not np.isfinite(weights).all().all() or (weights < 0).any().any()
            or (weights.sum(axis=1) > 1.0000001).any()):
        raise ValueError("Expected fully funded long-only weights")
    weights.iloc[-1] = 0.  # liquidate at the final close
    returns = prices[weights.columns].pct_change(fill_method=None).loc[weights.index]
    held = np.zeros(len(weights.columns))
    rows = []
    trade = weights.index.isin(rebalance) if rebalance is not None else np.ones(len(weights), dtype=bool)
    trade[-1] = True
    for target, change, execute in zip(weights.to_numpy(), returns.to_numpy(), trade):
        gross = held @ change
        drift = held * (1 + change) / (1 + gross)
        if not execute:
            target = drift
        cost = 0.0
        # Solve for turnover on post-fee equity, including sales to fund costs.
        for _ in range(6):
            turnover = np.abs(target * (1 - cost) - drift).sum()
            cost = fee * turnover
        rows.append((gross - (1 + gross) * cost, turnover, held.sum(), (held > 0).sum()))
        held = target
    return pd.DataFrame(rows, index=weights.index, columns=["net", "turnover", "exposure", "positions"])


def compare(prices, signals, fee):
    book = ledger(prices, signals, fee)
    r = prices.pct_change(fill_method=None).loc[book.index]
    return book, pd.DataFrame({"Strategy": book.net, "SPY": r.SPY,
                                "Equal weight": r[signals.columns].mean(axis=1)})


def drawdown(r):
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax().clip(lower=1) - 1


def metrics(r):
    return pd.DataFrame({"CAGR": (1 + r).prod() ** (252 / len(r)) - 1,
                         "Volatility": r.std() * np.sqrt(252),
                         "Sharpe": np.sqrt(252) * r.mean() / r.std().replace(0, np.nan),
                         "Max DD": drawdown(r).min()})
