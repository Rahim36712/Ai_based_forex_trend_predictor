"""Focused checks for target alignment, leakage boundaries, and trade execution timing."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from evaluate import make_trade_table
from features import make_features
from train import expanding_window_splits
from data_pipeline import clean_ohlcv


def synthetic_ohlc(rows: int = 240, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=rows)
    close = 1.1 * np.exp(np.cumsum(rng.normal(0, 0.002, rows)))
    open_price = close * (1 + rng.normal(0, 0.0005, rows))
    high = np.maximum(open_price, close) * (1 + rng.uniform(0.0001, 0.001, rows))
    low = np.minimum(open_price, close) * (1 - rng.uniform(0.0001, 0.001, rows))
    return pd.DataFrame(
        {"Open": open_price, "High": high, "Low": low, "Close": close, "Volume": 0.0},
        index=dates,
    )


class PipelineTests(unittest.TestCase):
    def test_ohlc_cleaning_sorts_deduplicates_and_drops_invalid_bars(self) -> None:
        dates = pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-01", "2024-01-03"])
        prices = pd.DataFrame(
            {
                "Open": [1.10, 1.00, 1.02, 1.20],
                "High": [1.12, 1.04, 1.06, 1.15],
                "Low": [1.08, 0.98, 1.00, 1.18],
                "Close": [1.11, 1.03, 1.05, 1.19],
                "Volume": [0, 0, 0, 0],
            },
            index=dates,
        )
        cleaned = clean_ohlcv(prices)
        self.assertEqual(len(cleaned), 2)
        self.assertTrue(cleaned.index.is_monotonic_increasing)
        self.assertFalse(cleaned.index.has_duplicates)
        self.assertAlmostEqual(cleaned.iloc[0]["Close"], 1.05)

    def test_forward_label_matches_close_n_candles_ahead(self) -> None:
        prices = synthetic_ohlc()
        horizon = 5
        dataset = make_features(prices, horizon=horizon)
        date = prices.index[120]
        expected_return = prices.loc[prices.index[120 + horizon], "Close"] / prices.loc[date, "Close"] - 1
        self.assertAlmostEqual(dataset.loc[date, "forward_return"], expected_return, places=12)
        self.assertEqual(dataset.loc[date, "target"], int(expected_return > 0))
        self.assertEqual(int(dataset["horizon"].iloc[0]), horizon)
        self.assertNotIn(prices.index[-1], dataset.index)

    def test_features_at_t_do_not_change_when_later_prices_change(self) -> None:
        prices = synthetic_ohlc()
        cutoff = prices.index[160]
        changed = prices.copy()
        future_rows = changed.index > cutoff
        changed.loc[future_rows, ["Open", "High", "Low", "Close"]] *= 1.25

        original_features = make_features(prices, horizon=5)
        changed_features = make_features(changed, horizon=5)
        predictor_columns = [
            column for column in original_features.columns
            if column not in {"target", "forward_return", "horizon"}
        ]
        pd.testing.assert_frame_equal(
            original_features.loc[:cutoff, predictor_columns],
            changed_features.loc[:cutoff, predictor_columns],
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_walk_forward_splits_purge_training_labels_reaching_test(self) -> None:
        horizon = 5
        splits = expanding_window_splits(100, horizon, n_splits=5, initial_train_fraction=0.60)
        previous_train_size = 0
        for _, train_indices, test_indices in splits:
            self.assertLess(train_indices[-1] + horizon, test_indices[0])
            self.assertGreater(len(train_indices), previous_train_size)
            previous_train_size = len(train_indices)

    def test_backtest_enters_next_open_exits_at_horizon_close_without_overlap(self) -> None:
        dates = pd.bdate_range("2024-01-01", periods=20)
        prices = pd.DataFrame(
            {
                "Date": dates,
                "Open": np.arange(100.0, 120.0),
                "Close": np.arange(100.5, 120.5),
            }
        )
        model_names = ["Logistic Regression", "Random Forest", "XGBoost"]
        predictions = pd.DataFrame(
            [
                {
                    "Date": date,
                    "fold": 1,
                    "model": model,
                    "actual": 1,
                    "predicted": 1 if model != "Random Forest" else 0,
                    "probability_up": 0.7,
                    "forward_return": 0.01,
                    "horizon": 2,
                }
                for model in model_names
                for date in dates[:8]
            ]
        )

        trades = make_trade_table(predictions, prices, horizon=2, transaction_cost_bps=0)
        logistic_trade = trades[(trades["model"] == "Logistic Regression")].iloc[0]
        short_trade = trades[(trades["model"] == "Random Forest")].iloc[0]
        self.assertEqual(logistic_trade["entry_date"], dates[1])
        self.assertEqual(logistic_trade["exit_date"], dates[2])
        expected_long = prices.loc[2, "Close"] / prices.loc[1, "Open"] - 1
        expected_short = (prices.loc[1, "Open"] - prices.loc[2, "Close"]) / prices.loc[1, "Open"]
        self.assertAlmostEqual(logistic_trade["strategy_return"], expected_long, places=12)
        self.assertAlmostEqual(short_trade["strategy_return"], expected_short, places=12)

        signal_positions = trades[trades["model"] == "Logistic Regression"]["signal_date"].map(
            {date: position for position, date in enumerate(dates)}
        ).to_numpy()
        self.assertTrue(np.all(np.diff(signal_positions) >= 2))


if __name__ == "__main__":
    unittest.main()
