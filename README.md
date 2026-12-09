# ML-Driven Momentum Trading Strategy

Experiment: can a LightGBM classifier, retrained walk-forward, pick next-day winners among 15 large-cap US stocks well enough to beat simple benchmarks after costs?

> **Status: results are not stored in this repository.** An earlier version of this project reported a Sharpe ratio and drawdown; those numbers came from code with several bugs (see "What was fixed") and are **invalid**. Run the notebook yourself and read the Section 9 table. Do not quote numbers from earlier versions.

## Pipeline

1. **Data:** daily prices from Yahoo Finance (`yfinance`) for 15 stocks, SPY, ^VIX, TLT, SHY from 2015. Cached to `stock_data_cache.pkl` (rebuilt automatically if columns are missing).
2. **Features (26):** lagged returns, rolling stats, momentum, RSI, MACD, Bollinger position, volume spike, volatility ratio, breakout, trends, plus market-wide VIX level/change, TLT-SHY return spread, SPY 5-day return.
3. **Target:** next-day return above +1.5%.
4. **Walk-forward:** expanding window, first test fold starts at 50% of dates, retrained every 63 trading days. Per fold the early-stopping set is the last 15% of *training* dates (with a one-date gap); the test fold is used only for prediction.
5. **Positions** (decided at the close of day t, earned on t to t+1): hold only if SPY > 200-day MA; probability >= 0.54; positive 5-day trend; top 5 by probability; minimum 3-day hold except that regime exits are respected.
6. **Sizing:** inverse 20-day volatility, normalised, each weight capped at 40% (not renormalised, so exposure can be under 100%; remainder is cash).
7. **Costs:** 15 bps per unit of traded weight, `sum |w_t - w_(t-1)|`, including exits and daily re-weighting.
8. **Evaluation:** every out-of-sample date (cash days count as 0), net of costs, against three benchmarks: equal-weight all 15 stocks, SPY buy and hold, and a regime-only benchmark (equal-weight 15 when SPY > 200-day MA). The regime-only line shows how much comes from the filter rather than the ML model.

## Run

```bash
git clone https://github.com/Shivansh-96/ML-Trading-Strategy.git
cd ML-Trading-Strategy
pip install -r requirements.txt
jupyter notebook ml_trading_strategy.ipynb   # run all cells; Section 9 prints the results
```

The first run downloads data (needs internet); later runs use the cache. Delete `stock_data_cache.pkl` to refresh.

## What was fixed (vs. the original version)

- Early stopping used each *test* fold as its evaluation set (leakage); now uses a validation block from the end of the training data.
- Returns were computed only on days with an open position (about half the days), inflating annualised return and Sharpe; now all days.
- Costs were a flat 15 bps per trade regardless of weight and exits were never charged; now charged on traded weight.
- The "benchmark" averaged only the stocks the strategy held; now three proper benchmarks.
- Rolling volatility was computed on out-of-sample rows only (first 20 days untradable); now uses the precomputed 20-day volatility feature.
- Forced minimum holds could override the regime filter; fixed.
- The stale-cache branch deleted the file but kept using the old data; now rebuilds.
- Hard-coded results in the notebook header disagreed with the notebook's own output; removed.
- The code was smoke-tested end to end on synthetic random-walk data (no real signal) and behaved as expected: no positive edge after costs.

## Limitations

- 15 hand-picked tickers that are large caps today: hindsight and survivorship bias.
- `PROB_THRESHOLD`, `TOP_N`, minimum hold and the cap may have been chosen while looking at this same out-of-sample period; if so, results are optimistic.
- Long-only, a single run, no confidence intervals; costs are a flat assumption; Sharpe has no risk-free rate.
- Feature importance from the last fold is weak evidence. Macro features are identical across stocks on a given day, so they can inform *when* to trade, not *which* stock.
