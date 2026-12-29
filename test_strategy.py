import unittest
import numpy as np
import pandas as pd
from backtest import ledger, compare, drawdown


class AccountingTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.date_range("2019-12-31", periods=6)
        self.prices = pd.DataFrame({"A": 100., "B": 100., "SPY": 100.}, index=self.days)
        self.signals = pd.DataFrame({"A": [0., .4, .4, 0., 0., 0.], "B": 0.}, index=self.days)

    def test_entry_exit_and_cash(self):
        book = ledger(self.prices, self.signals, .001)
        self.assertEqual(len(book), 5)
        self.assertAlmostEqual(book.net.iloc[1], -.0004 / 1.0004)
        self.assertAlmostEqual(book.net.iloc[3], -.0004)
        self.assertEqual(book.net.iloc[-1], 0.)

    def test_no_fill_at_signal_close_and_independent_benchmark(self):
        self.prices["A"] = [100., 110., 121., 133.1, 133.1, 133.1]
        book, r = compare(self.prices, self.signals, 0.)
        np.testing.assert_allclose(book.net, [0, 0, .04, 0, 0])
        self.assertAlmostEqual(r["Equal weight"].iloc[0], .05)
        self.assertGreater(book.turnover.iloc[2], 0.)

    def test_initial_loss(self):
        self.assertAlmostEqual(drawdown(pd.Series([-.1, .2])).iloc[0], -.1)

    def test_terminal_sale(self):
        self.signals["A"] = 1.
        book = ledger(self.prices, self.signals, .001)
        self.assertAlmostEqual(book.net.iloc[-1], -.001)


class ModelTests(unittest.TestCase):
    def test_purge_unobserved_labels(self):
        from strategy import split
        dates = pd.date_range("2020-01-01", periods=12, name="date")
        frame = pd.DataFrame({"known": dates.to_series().shift(-2)})
        train, valid = split(frame, dates[9], dates[5])
        self.assertEqual(list(train.index), list(dates[:3]))
        self.assertEqual(list(valid.index), list(dates[5:7]))

    def test_execution_aligned_target(self):
        from strategy import technical
        days = pd.date_range("2020-01-01", periods=4)
        data = technical(pd.Series([100., 100., 103., 103.], index=days), 100)
        self.assertTrue(data.target.iloc[0])
        self.assertFalse(data.target.iloc[1])
        self.assertEqual(data.known.iloc[0], days[2])

    def test_hold_capacity_and_regime_override(self):
        from strategy import allocate
        scores = pd.DataFrame([[.6]*5+[0.], [0.]*5+[.9], [.8]*6])
        w = allocate(scores, scores*0+1, scores*0+.2, pd.Series([True, True, False]))
        self.assertEqual((w.iloc[1] > 0).sum(), 5)
        self.assertEqual(w.iloc[1, 5], 0.)
        self.assertEqual(w.iloc[2].sum(), 0.)
        self.assertTrue((w.sum(axis=1) <= 1.0000001).all())


class WeeklyTests(unittest.TestCase):
    def test_hold_without_daily_trades(self):
        prices = pd.DataFrame({"A": [1, 1, 1, 2, 3, 3]},
                              index=pd.date_range("2019-12-31", periods=6))
        signals = pd.DataFrame({"A": [.5]}, index=prices.index[1:2])
        book = ledger(prices, signals, 0, rebalance=prices.index[2:3])
        np.testing.assert_allclose(book.net, [0, 0, .5, 1/3, 0])
        np.testing.assert_allclose(book.turnover, [0, .5, 0, 0, .75])

    def test_rank_buffer(self):
        from weekly import select
        scores = pd.Series(range(10, 0, -1))
        self.assertEqual(select(scores, [7, 8]), [7, 0, 1, 2, 3])

    def test_five_session_label(self):
        from weekly import labels
        prices = pd.DataFrame(1., index=range(8), columns=range(15))
        prices.iloc[1, 0] = 4
        prices.iloc[6, 0] = 2
        prices.iloc[6, 1] = 3
        result = labels(prices)
        self.assertEqual(result.iloc[0, 0], 0)
        self.assertEqual(result.iloc[0, 1], 4)
        self.assertTrue(result.iloc[-6:].isna().all().all())
