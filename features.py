"""Build causal technical indicators and the forward-direction target."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE
from xgboost import XGBClassifier


RANDOM_STATE = 42


def select_features_with_xgb_rfe(
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[list[str], np.ndarray]:
    """Select about half the features with fold-local XGBoost gain-based RFE.

    Call this with training rows from one walk-forward fold only. It returns the
    selected feature names and each input feature's RFE rank (rank 1 is selected).
    """
    if x_train.empty or x_train.shape[1] == 0:
        raise ValueError("Feature selection requires at least one training row and feature.")
    selected_count = min(x_train.shape[1], max(5, int(np.ceil(x_train.shape[1] / 2))))
    selector_estimator = XGBClassifier(
        n_estimators=80,
        max_depth=2,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=5,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        importance_type="gain",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbosity=0,
    )
    selector = RFE(
        estimator=selector_estimator,
        n_features_to_select=selected_count,
        step=2,
        importance_getter="auto",
    )
    selector.fit(x_train, y_train)
    selected = [feature for feature, is_selected in zip(x_train.columns, selector.support_) if is_selected]
    return selected, selector.ranking_


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    average_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    average_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + relative_strength))
    result = result.mask((average_loss == 0) & (average_gain > 0), 100)
    result = result.mask((average_loss == 0) & (average_gain == 0), 50)
    return result


def make_features(prices: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Create only trailing-window features; target uses the close N bars ahead.

    The output's ``forward_return`` and ``target`` are labels/evaluation fields,
    never model predictors. The first rows with incomplete indicator windows and
    the final ``horizon`` rows without a known future outcome are removed.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1 candle")

    data = prices.copy()
    data.index = pd.to_datetime(data.index, errors="coerce")
    data = data.loc[~data.index.isna()].sort_index()
    for column in ["Open", "High", "Low", "Close"]:
        if column not in data.columns:
            raise ValueError(f"Input price data must contain {column!r}.")
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["Open", "High", "Low", "Close"])

    open_price = data["Open"]
    high = data["High"]
    low = data["Low"]
    close = data["Close"]
    log_return = np.log(close).diff()

    features: dict[str, pd.Series] = {}

    # Lagged returns and realized volatility use observations through date t only.
    for lag in [1, 2, 3, 5, 10, 20]:
        features[f"return_{lag}"] = close.pct_change(lag, fill_method=None)
    for window in [5, 10, 20]:
        features[f"realized_volatility_{window}"] = (
            log_return.rolling(window).std() * np.sqrt(252)
        )

    features["rsi_14"] = _rsi(close, 14) / 100.0

    ema_12 = close.ewm(span=12, min_periods=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, min_periods=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, min_periods=9, adjust=False).mean()
    features["macd"] = macd / close
    features["macd_signal"] = macd_signal / close
    features["macd_histogram"] = (macd - macd_signal) / close

    middle_band = close.rolling(20).mean()
    band_std = close.rolling(20).std()
    upper_band = middle_band + 2 * band_std
    lower_band = middle_band - 2 * band_std
    features["bollinger_width_20"] = (upper_band - lower_band) / middle_band
    features["bollinger_percent_b_20"] = (close - lower_band) / (upper_band - lower_band)

    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1
    ).max(axis=1)
    atr_14 = true_range.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    features["atr_14_pct"] = atr_14 / close

    lowest_14 = low.rolling(14).min()
    highest_14 = high.rolling(14).max()
    stochastic_k = 100 * (close - lowest_14) / (highest_14 - lowest_14)
    features["stochastic_k_14"] = stochastic_k / 100.0
    features["stochastic_d_3"] = stochastic_k.rolling(3).mean() / 100.0

    ema_10 = close.ewm(span=10, min_periods=10, adjust=False).mean()
    ema_20 = close.ewm(span=20, min_periods=20, adjust=False).mean()
    sma_20 = close.rolling(20).mean()
    sma_50 = close.rolling(50).mean()
    features["ema_10_20_spread"] = (ema_10 - ema_20) / close
    features["sma_20_50_spread"] = (sma_20 - sma_50) / close

    features["intraday_return"] = close / open_price - 1
    features["daily_range_pct"] = (high - low) / close
    features["close_location"] = (close - low) / (high - low)

    feature_frame = pd.DataFrame(features, index=data.index)
    forward_return = close.shift(-horizon) / close - 1
    result = feature_frame.copy()
    result["target"] = (forward_return > 0).astype("float")
    result["forward_return"] = forward_return
    result["horizon"] = horizon
    result.index.name = "Date"
    result = result.replace([np.inf, -np.inf], np.nan).dropna()
    result["target"] = result["target"].astype("int8")
    result["horizon"] = result["horizon"].astype("int16")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/eurusd_daily.csv", help="Clean OHLCV CSV from data_pipeline.py.")
    parser.add_argument("--output", default=None, help="Output CSV; default includes the horizon in its filename.")
    parser.add_argument("--horizon", type=int, default=5, help="Candles ahead for the up/down label.")
    args = parser.parse_args()

    prices = pd.read_csv(args.input, parse_dates=["Date"], index_col="Date")
    dataset = make_features(prices, horizon=args.horizon)
    output = Path(args.output or f"data/processed/features_h{args.horizon}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output, index_label="Date", date_format="%Y-%m-%d")
    print(f"Saved {len(dataset):,} labeled rows with {len(dataset.columns) - 3} features to {output}")
    print(f"Positive label rate: {dataset['target'].mean():.3f}")


if __name__ == "__main__":
    main()
