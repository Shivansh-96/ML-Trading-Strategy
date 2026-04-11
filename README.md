# ML-Driven Momentum Trading Strategy

A machine learning trading strategy using LightGBM to predict next-day equity moves,
with walk-forward validation, macro regime filtering, and inverse-volatility sizing.

## Overview

Predicts next-day upward moves (>1.5%) across 15 large-cap US equities using
technical and macro features. Strategy goes long top-ranked stocks daily,
filtered by bull market regime and ML confidence threshold.

## Key Features

- **LightGBM classifier** — retrained every 3 months via walk-forward validation
- **26 features** — RSI, MACD, Bollinger Bands, volume spikes, breakouts, VIX, yield spread
- **Regime filter** — long-only when SPY > 200-day MA
- **Inverse-volatility sizing** — high-vol stocks get smaller weights
- **Transaction costs** — 15bps per trade applied throughout

## Results (Out-of-Sample)

| Metric | Value |
|---|---|
| Annualised Return | 20.86% |
| Sharpe Ratio | 0.919 |
| Max Drawdown | -28.07% |
| Avg Positions/Day | 2.4 |
| Bull Market Days | 81% |

## Tech Stack

- Python
- LightGBM — gradient boosted classifier
- yfinance — market data (Yahoo Finance)
- pandas / numpy — data processing
- matplotlib — visualization

## How to Run

```bash
git clone https://github.com/Shivansh-96/ML-Trading-Strategy.git
cd ML-Trading-Strategy
pip install lightgbm yfinance pandas numpy matplotlib
jupyter notebook ml_trading_strategy.ipynb
```

## Data Source

Yahoo Finance via `yfinance`. First run downloads and caches data automatically.
Delete `stock_data_cache.pkl` to force a fresh download.