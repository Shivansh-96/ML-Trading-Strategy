# ML Trading Strategy

A walk-forward study of whether LightGBM scores for large upward moves can support a long-only portfolio of 15 US stocks.

## Walk-forward results, 2020–2025

| Portfolio | CAGR | Annual volatility | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| ML after costs | 2.05% | 16.07% | 0.207 | −35.96% |
| SPY | 15.03% | 20.74% | 0.779 | −33.72% |
| All 15 stocks, equal weight | 23.80% | 24.81% | 0.985 | −34.00% |

The model underperformed both benchmarks and experienced a deeper drawdown. Exposure averaged 27.9%, with 920 sessions starting in cash. The results include those sessions and a 15 bp charge per dollar traded.

## How the experiment works

- At close t, use 24 features including momentum, RSI, MACD, volatility, volume, VIX, SPY and the difference between TLT and SHY daily returns. The label asks whether the return from close t+1 to close t+2 exceeds 1.5%.
- Retrain every 63 sessions, including a partial final fold. Reserve the preceding 252 sessions for early stopping and fit on earlier expanding history. Only labels realized strictly before the next partition enter training or validation. Test outcomes never determine tree count.
- Require SPY above its 200-day average, positive five-day stock momentum and a score of at least 0.54 for entry. Class weighting makes the score unsuitable as a calibrated probability. Select up to five names, reserving slots for existing holdings under three sessions old. A bearish regime overrides the hold rule at the next execution.
- Normalize inverse 20-day volatility weights using annualized volatility clipped to 5–80%. Cap each position at 40% and leave residual cash uninvested.
- Inspect the fold dates and mean share of split gain in the notebook. Feature importance alone cannot identify a source of excess return. The classification horizon is one session while the minimum holding period can extend exposure.

## Accounting and limitations

Signals formed after the close execute at the next session's close. The portfolio starts in cash. Fees apply to changes from drifted holdings, including rebalancing and final liquidation. All 1,508 SPY sessions count. Cash and the Sharpe risk-free rate are zero. CAGR uses 252 sessions per year. Drawdowns include starting capital. SPY buy-and-hold and the daily rebalanced equal-weight universe are gross reference portfolios without fees.

The stock list in [strategy.py](strategy.py) is fixed retrospectively and subject to selection and survivorship bias. Historical testing informed the research design. These figures do not establish live profitability. Fills assume adjusted close returns and a flat trading charge, with no separate market impact or capacity model.

## Reproduce

From the repository root using Python 3.12 in a fresh virtual environment, run the commands below. The tests work offline.

```bash
python -m pip install -r requirements.txt
python -m unittest
python strategy.py
jupyter lab ml_trading_strategy.ipynb
```

[backtest.py](backtest.py) downloads 2015–2025 daily bars from Yahoo Finance's chart endpoint and caches CSVs under `data/`. The endpoint can rate-limit requests. Retry later if needed. Preserve the cache to repeat the same run, since the provider can revise adjusted prices. The [notebook](ml_trading_strategy.ipynb) generates the charts and diagnostics from the same code as the command-line run.
