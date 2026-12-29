"""Expanding-window LightGBM research strategy."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from backtest import compare, market, metrics

tickers = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "TSLA", "NVDA", "JPM",   "V",    "UNH",
    "HD",   "PG",   "MA",    "DIS",  "ADBE"
]
features = [
    "lag_1", "lag_2", "lag_3",
    "rolling_mean_5", "rolling_mean_10",
    "rolling_std_5",  "rolling_std_10",
    "momentum_3", "momentum_5",
    "direction_3",
    "price_vs_ma",
    "RSI", "RSI_momentum",
    "volume_spike",
    "volatility_ratio",
    "breakout_up",
    "trend_20",
    "MACD_hist",
    "BB_position",
    "up_days_5",
    "VIX_level", "VIX_change",
    "bond_return_spread",
    "SPY_return_5",
]



def technical(close, volume):
    data = pd.DataFrame({"Close": close, "Volume": volume, "Return": close.pct_change()})
    # Lagged returns
    data["lag_1"] = data["Return"].shift(1)
    data["lag_2"] = data["Return"].shift(2)
    data["lag_3"] = data["Return"].shift(3)

    # Rolling statistics
    data["rolling_mean_5"]  = data["Return"].rolling(5).mean()
    data["rolling_mean_10"] = data["Return"].rolling(10).mean()
    data["rolling_std_5"]   = data["Return"].rolling(5).std()
    data["rolling_std_10"]  = data["Return"].rolling(10).std()

    # Momentum
    data["momentum_3"]  = data["Close"].pct_change(3,  fill_method=None)
    data["momentum_5"]  = data["Close"].pct_change(5,  fill_method=None)
    data["direction_3"] = np.sign(data["Return"]).rolling(3).sum()

    # Price vs MA
    data["ma_10"]       = data["Close"].rolling(10).mean()
    data["price_vs_ma"] = data["Close"] / data["ma_10"] - 1

    # RSI (14-day)
    delta = data["Close"].diff()
    gain  = delta.where(delta > 0, 0).rolling(14).mean()
    loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
    data["RSI"]          = 100 - (100 / (1 + gain / loss))
    data["RSI_momentum"] = data["RSI"].diff(3)

    # Volume spike
    data["volume_mean"]  = data["Volume"].rolling(10).mean()
    data["volume_spike"] = data["Volume"] / data["volume_mean"]

    # Volatility ratio
    data["volatility_10"]    = data["Return"].rolling(10).std()
    data["volatility_20"]    = data["Return"].rolling(20).std()
    data["volatility_ratio"] = data["volatility_10"] / data["volatility_20"]

    # MACD histogram
    ema_12 = data["Close"].ewm(span=12).mean()
    ema_26 = data["Close"].ewm(span=26).mean()
    macd   = ema_12 - ema_26
    data["MACD_hist"] = macd - macd.ewm(span=9).mean()

    # Bollinger Band position
    bb_mid = data["Close"].rolling(20).mean()
    bb_std = data["Close"].rolling(20).std()
    data["BB_position"] = (data["Close"] - bb_mid) / (2 * bb_std)

    # Bullish consistency
    data["up_days_5"] = (data["Return"] > 0).rolling(5).sum()

    # Breakout (shifted to prevent lookahead bias)
    data["rolling_high"] = data["Close"].rolling(20).max().shift(1)
    data["breakout_up"]  = (data["Close"] > data["rolling_high"]).astype(int)

    # Trend
    data["trend_20"] = data["Close"].pct_change(20, fill_method=None)


    # Signal at t, buy at t+1 close, hold until t+2 close.
    data["target"] = data.Return.shift(-2) > .015
    data["known"] = close.index.to_series().shift(-2)
    return data


def panel(prices, volume):
    macro = pd.DataFrame(index=prices.index)
    macro["VIX_level"] = prices["^VIX"]
    macro["VIX_change"] = prices["^VIX"].pct_change(5)
    macro["bond_return_spread"] = prices.TLT.pct_change() - prices.SHY.pct_change()
    macro["SPY_return_5"] = prices.SPY.pct_change(5)
    if volume[tickers].isna().any().any():
        raise ValueError("Missing stock volume")
    return pd.concat({s: technical(prices[s], volume[s]).join(macro) for s in tickers},
                     names=["stock", "date"]).swaplevel().sort_index()


def split(frame, start, validation):
    dates = frame.index.get_level_values("date")
    train = frame.known < validation
    valid = (dates >= validation) & (frame.known < start)
    return frame.loc[train], frame.loc[valid]


def predictions(frame):
    calendar = frame.index.unique("date")
    scores, audit, importance = [], [], []
    for i in range(calendar.searchsorted("2020-01-01"), len(calendar), 63):
        start = calendar[i]
        train, valid = split(frame, start, calendar[i-252])
        test = frame.loc[start:calendar[min(i+62, len(calendar)-1)]]
        model = lgb.LGBMClassifier(n_estimators=500, learning_rate=.03, max_depth=5,
                                   num_leaves=20, min_child_samples=30, colsample_bytree=.8,
                                   class_weight="balanced", random_state=42, n_jobs=2, verbosity=-1)
        model.fit(train[features], train.target, eval_X=valid[features], eval_y=valid.target,
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        scores.append(pd.Series(model.predict_proba(test[features])[:, 1], index=test.index))
        importance.append(pd.Series(model.booster_.feature_importance("gain"), index=features))
        audit.append((start, train.known.max(), valid.known.max(), model.best_iteration_))
    folds = pd.DataFrame(audit, columns=["start", "last_train_label", "last_validation_label", "trees"])
    return pd.concat(scores).unstack(), folds, pd.DataFrame(importance)


def allocate(scores, trend, vol, bull):
    weights = scores * 0.
    held = {}
    for day, row in scores.iterrows():
        if not bull.at[day]:
            held.clear()
            continue
        # Protect the first three holding intervals unless the regime switches.
        selected = [s for s in held if held[s] < 3]
        eligible = row[(row >= .54) & (trend.loc[day] > 0)].drop(selected, errors="ignore")
        selected += list(eligible.nlargest(5 - len(selected)).index)
        held = {s: held.get(s, 0) + 1 for s in selected}
        if selected:
            inv = 1 / vol.loc[day, selected].clip(.05, .8)
            weights.loc[day, selected] = (inv / inv.sum()).clip(upper=.4)
    return weights


def run():
    prices, volume = market(tickers + ["^VIX", "TLT", "SHY"])
    scores, folds, importance = predictions(panel(prices, volume))
    stocks = prices[tickers]
    vol = stocks.pct_change().rolling(20).std() * np.sqrt(252)
    bull = prices.SPY > prices.SPY.rolling(200).mean()
    weights = allocate(scores, stocks.pct_change(5), vol, bull)
    book, returns = compare(prices, weights, .0015)
    return book, returns, folds, importance


if __name__ == "__main__":
    book, returns, folds, importance = run()
    print(folds.to_string(index=False))
    print(metrics(returns))
    print(book.mean(), len(book), (book.exposure == 0).sum())
