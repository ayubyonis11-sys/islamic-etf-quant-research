import ast
import json
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Quant_Research_Platform.ipynb"


def notebook_cell(index):
    with NOTEBOOK.open(encoding="utf-8") as handle:
        notebook = json.load(handle)
    return "".join(notebook["cells"][index]["source"])


def load_engine():
    config = types.ModuleType("config")
    settings = types.ModuleType("config.settings")
    settings.INITIAL_CAPITAL = 100_000.0
    settings.TRANSACTION_COST = 0.001
    settings.SLIPPAGE = 0.0005
    settings.RISK_FREE_RATE = 0.05
    config.settings = settings
    sys.modules["config"] = config
    sys.modules["config.settings"] = settings

    loguru = types.ModuleType("loguru")
    loguru.logger = types.SimpleNamespace(debug=lambda *args, **kwargs: None)
    sys.modules["loguru"] = loguru

    backtest = types.ModuleType("backtest")
    backtest.__path__ = []
    metrics = types.ModuleType("backtest.metrics")
    metrics.compute_backtest_metrics = lambda *args, **kwargs: {}
    backtest.metrics = metrics
    sys.modules["backtest"] = backtest
    sys.modules["backtest.metrics"] = metrics

    namespace = {"__name__": "notebook_engine_test"}
    exec(notebook_cell(24).split("\n", 1)[1], namespace)
    return namespace


def load_backtest_metrics():
    source = "\n".join(notebook_cell(23).splitlines()[1:])
    namespace = {"np": np, "pd": pd}
    exec(compile(source, "<backtest-metrics>", "exec"), namespace)
    return namespace


class BacktestRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = load_engine()

    def test_purchase_deducts_cash_and_covers_entry_and_exit_costs(self):
        engine = self.engine["BacktestEngine"](
            initial_capital=1000.0,
            transaction_cost=0.001,
            slippage=0.0005,
            risk_free_rate=0.05,
        )
        index = pd.to_datetime(["2024-01-01", "2024-01-02"])
        prices = pd.Series([100.0, 110.0], index=index)
        signals = pd.Series([1, 0], index=index)

        result = engine.run(prices, signals)
        trade = result.trades[0]

        ep = 100.0 * (1.0 + 0.0005)
        purchase_amount = 1000.0 - 1000.0 * 0.001
        shares = purchase_amount / ep
        exit_price = 110.0 * (1.0 - 0.0005)
        exit_cost = shares * exit_price * 0.001
        expected_pnl = (
            shares * exit_price - exit_cost
            - shares * ep
            - 1000.0 * 0.001
        )
        self.assertAlmostEqual(trade.pnl, expected_pnl)
        self.assertAlmostEqual(result.equity_curve.iloc[0], shares * 100.0)
        self.assertLess(result.equity_curve.iloc[0], 1000.0)

    def test_momentum_and_ml_signals_execute_one_close_later(self):
        momentum = self.engine["momentum_signals"]
        ml = self.engine["ml_signals"]

        prices = pd.Series([100.0, 101.0, 102.0, 103.0, 102.0])
        momentum_signals = momentum(prices, window=2)
        pd.testing.assert_series_equal(
            momentum_signals,
            pd.Series([0, 0, 1, 1, 1], name="Mom"),
            check_dtype=False,
        )

        predictions = pd.Series([0.004, 0.004, -0.004, 0.004])
        ml_signals = ml(predictions)
        pd.testing.assert_series_equal(
            ml_signals,
            pd.Series([0, 1, 1, 0], name="ML"),
            check_dtype=False,
        )

    def test_open_position_is_liquidated_at_end_of_backtest(self):
        engine = self.engine["BacktestEngine"](
            initial_capital=1000.0,
            transaction_cost=0.001,
            slippage=0.0005,
            risk_free_rate=0.05,
        )
        index = pd.to_datetime(["2024-01-01", "2024-01-02"])
        prices = pd.Series([100.0, 110.0], index=index)
        signals = pd.Series([1, 1], index=index)

        result = engine.run(prices, signals)
        trade = result.trades[0]

        self.assertEqual(trade.exit_date, index[-1])
        self.assertLess(result.equity_curve.iloc[-1], 1100.0)
        self.assertAlmostEqual(trade.pnl, result.equity_curve.iloc[-1] - 1000.0)

    def test_backtest_rejects_nonpositive_prices_and_nonbinary_signals(self):
        engine = self.engine["BacktestEngine"](initial_capital=1000.0)
        index = pd.to_datetime(["2024-01-01", "2024-01-02"])

        with self.assertRaisesRegex(ValueError, "positive"):
            engine.run(pd.Series([100.0, 0.0], index=index), pd.Series([0, 1], index=index))
        with self.assertRaisesRegex(ValueError, "only 0, 1"):
            engine.run(pd.Series([100.0, 101.0], index=index), pd.Series([0, 2], index=index))


class BacktestMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compute_metrics = staticmethod(
            load_backtest_metrics()["compute_backtest_metrics"]
        )

    def test_total_return_and_drawdown_include_initial_capital(self):
        index = pd.to_datetime(["2024-01-01", "2024-01-02"])
        equity = pd.Series([990.0, 1089.0], index=index)

        result = self.compute_metrics(equity, risk_free_rate=0.0, initial_capital=1000.0)

        self.assertAlmostEqual(result["total_return"], 0.089)
        self.assertAlmostEqual(result["max_drawdown"], -0.01)

    def test_negative_returns_are_reported_without_clipping(self):
        equity = pd.Series(
            [990.0, 900.0],
            index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
        )

        result = self.compute_metrics(
            equity,
            risk_free_rate=0.0,
            initial_capital=1000.0,
        )

        self.assertAlmostEqual(result["total_return"], -0.1)

    def test_rolling_sharpe_retains_date_index(self):
        index = pd.date_range("2024-01-01", periods=70, freq="D")
        equity = pd.Series(np.linspace(100.0, 120.0, len(index)), index=index)

        result = self.compute_metrics(equity, risk_free_rate=0.0, initial_capital=100.0)

        self.assertTrue(result["_roll_sharpe_series"].index.equals(index))


class WalkForwardRegressionTests(unittest.TestCase):
    def test_lstm_sequences_cover_every_test_row_with_training_context(self):
        source = "\n".join(notebook_cell(20).splitlines()[1:])
        tree = ast.parse(source)
        function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_lstm_prediction_sequences"
        )
        module = ast.Module(body=[function], type_ignores=[])
        namespace = {"np": np}
        exec(compile(module, "<lstm-helper>", "exec"), namespace)

        train_tail = np.zeros((2, 3), dtype=np.float32)
        test = np.ones((5, 3), dtype=np.float32)
        sequences = namespace["_lstm_prediction_sequences"](train_tail, test, 3)
        self.assertEqual(sequences.shape, (5, 3, 3))
        np.testing.assert_array_equal(sequences[-1], test[-3:])

    def test_training_never_refits_full_history_for_predictions(self):
        train_source = notebook_cell(21)
        self.assertNotIn("model.fit(X, y)", train_source)
        self.assertIn("preds_arr = oos.to_numpy()", train_source)
        self.assertIn("save_predictions(recs)", train_source)

    def test_evaluate_rejects_prediction_count_mismatch(self):
        evaluate_source = notebook_cell(16)
        self.assertIn("len(preds) != len(vi)", evaluate_source)
        self.assertIn("oos_preds.iloc[vi] = preds", evaluate_source)


if __name__ == "__main__":
    unittest.main()
