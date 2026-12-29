# ML Trading Strategy

A walk-forward study of two LightGBM strategies on the same 15 US stocks with 15 bp per dollar traded.

## Walk-forward results, 2020–2025

| Portfolio | CAGR | Annual volatility | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| V2 weekly ranking | 25.63% | 24.67% | 1.049 | −40.38% |
| V1 daily classifier | 2.05% | 16.07% | 0.207 | −35.96% |
| SPY | 15.03% | 20.74% | 0.779 | −33.72% |
| All 15 stocks, equal weight | 23.80% | 24.81% | 0.985 | −34.00% |

V2 earned 1.83 percentage points more per year than the equal-weight basket, with a deeper drawdown. Average daily turnover fell from 18.62% to 8.68% versus V1, while equity exposure rose from 27.9% to 79.0%. These changes occurred together. The results cannot isolate the effect of ranking alone.

**Research limitation.** V2 was designed after reviewing V1 on these dates. The comparison reuses historical data and has no independent final holdout.

## V2 weekly ranking

[weekly.py](weekly.py) fits LightGBM LambdaRank annually on expanding history. Each training date groups the 15 stocks into five relevance levels by return from close t+1 through close t+6. All training returns must finish before the first prediction of the year.

Every fifth session, if SPY closes above its 200-day average, keep holdings ranked in the top eight and fill remaining slots from the highest ranks. This buffer reduces unnecessary replacements. Target 20% per stock across five holdings. Otherwise move to cash. Orders execute at the next close and weights drift between trades.

## V1 daily classifier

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
python weekly.py
jupyter lab ml_trading_strategy.ipynb
```

[backtest.py](backtest.py) downloads 2015–2025 daily bars from Yahoo Finance's chart endpoint and caches CSVs under `data/`. The endpoint can rate-limit requests. Retry later if needed. Preserve the cache to repeat the same run, since the provider can revise adjusted prices. The [notebook](ml_trading_strategy.ipynb) covers V1. Run `python weekly.py` for V2.
