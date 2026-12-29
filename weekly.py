"""V2: rank five-session returns and trade every fifth session."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from backtest import ledger, market, metrics
from strategy import features, panel, tickers


def labels(stocks):
    # Decision t, entry t+1, exit t+6. Higher relevance means higher return.
    future = stocks.shift(-6) / stocks.shift(-1) - 1
    return future.rank(axis=1, method="average").sub(1).floordiv(3)


def select(scores, held):
    order = scores.sort_values(ascending=False, kind="stable").index
    keep = [s for s in order[:8] if s in held]
    return (keep + [s for s in order if s not in keep])[:5]


def run():
    prices, volume = market(tickers + ["^VIX", "TLT", "SHY"])
    stocks = prices[tickers]
    x = panel(prices, volume)[features]
    y = labels(stocks)
    known = prices.index.to_series().shift(-6)
    days = prices.loc["2020":].index[:-1:5]
    bull = prices.SPY > prices.SPY.rolling(200).mean()
    weights = pd.DataFrame(0., index=days, columns=tickers)
    held = []
    for year in days.year.unique():
        test = days[days.year == year]
        train = known.index[known < test[0]][20:]
        model = lgb.LGBMRanker(objective="lambdarank", n_estimators=60,
                               num_leaves=7, learning_rate=.05, random_state=42,
                               n_jobs=2, verbosity=-1)
        rows = x.loc[train]
        target = y.loc[train].stack().reindex(rows.index).astype(int)
        model.fit(rows, target, group=rows.groupby(level="date").size().to_numpy())
        sample = x.loc[test]
        scores = pd.Series(model.predict(sample), index=sample.index).unstack()
        for day in test:
            held = select(scores.loc[day], held) if bull.at[day] else []
            weights.loc[day, held] = .2
    execution = prices.index[prices.index.get_indexer(days) + 1]
    return ledger(prices, weights, .0015, rebalance=execution)


if __name__ == "__main__":
    book = run()
    print(metrics(book.net.to_frame("V2")))
    print(book.mean())
