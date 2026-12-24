"""Score out-of-fold predictions, simulate non-overlapping trades, and plot results."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


RANDOM_STATE = 42
EXPECTED_MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]


def load_market_data(path: str | Path) -> pd.DataFrame:
    prices = pd.read_csv(path, parse_dates=["Date"])
    required = {"Date", "Open", "Close"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"Market data is missing columns: {sorted(missing)}")
    prices["Date"] = pd.to_datetime(prices["Date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    prices = prices.dropna(subset=["Date"]).drop_duplicates("Date", keep="last").sort_values("Date")
    for column in ["Open", "Close"]:
        prices[column] = pd.to_numeric(prices[column], errors="coerce")
    prices = prices.dropna(subset=["Open", "Close"]).reset_index(drop=True)
    if prices.empty:
        raise ValueError("No usable OHLC rows found in the market data.")
    return prices


def classification_summary(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    confusion_rows = []
    for model_name in EXPECTED_MODELS:
        subset = predictions[predictions["model"] == model_name]
        if subset.empty:
            raise ValueError(f"No out-of-fold predictions found for {model_name}.")
        actual = subset["actual"].astype(int).to_numpy()
        predicted = subset["predicted"].astype(int).to_numpy()
        probability = subset["probability_up"].astype(float).to_numpy()
        cm = confusion_matrix(actual, predicted, labels=[0, 1])
        rows.append(
            {
                "model": model_name,
                "n_predictions": len(subset),
                "accuracy": accuracy_score(actual, predicted),
                "precision_up": precision_score(actual, predicted, zero_division=0),
                "recall_up": recall_score(actual, predicted, zero_division=0),
                "f1_up": f1_score(actual, predicted, zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(actual, predicted),
                "roc_auc": roc_auc_score(actual, probability) if np.unique(actual).size == 2 else np.nan,
            }
        )
        confusion_rows.extend(
            [
                {"model": model_name, "actual": "down_or_flat", "predicted": "down_or_flat", "count": int(cm[0, 0])},
                {"model": model_name, "actual": "down_or_flat", "predicted": "up", "count": int(cm[0, 1])},
                {"model": model_name, "actual": "up", "predicted": "down_or_flat", "count": int(cm[1, 0])},
                {"model": model_name, "actual": "up", "predicted": "up", "count": int(cm[1, 1])},
            ]
        )
    return pd.DataFrame(rows), pd.DataFrame(confusion_rows)


def make_trade_table(
    predictions: pd.DataFrame,
    prices: pd.DataFrame,
    horizon: int,
    transaction_cost_bps: float,
) -> pd.DataFrame:
    """Use every Nth prediction date and trade from the next open to close t+N."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1 candle")
    if not 0 <= transaction_cost_bps < 10_000:
        raise ValueError("transaction_cost_bps must be in [0, 10000).")

    predictions = predictions.copy()
    predictions["Date"] = pd.to_datetime(predictions["Date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    if predictions["Date"].isna().any():
        raise ValueError("Prediction file contains invalid dates.")
    if predictions.duplicated(["Date", "model"]).any():
        raise ValueError("Prediction file contains duplicate rows for a model/date.")

    date_positions = {date: index for index, date in enumerate(prices["Date"])}
    reference = predictions[predictions["model"] == EXPECTED_MODELS[0]].sort_values("Date")
    if reference.empty:
        raise ValueError("No predictions available to set the out-of-sample trade dates.")
    reference_dates = reference["Date"].tolist()
    model_by_date = {
        model_name: group.set_index("Date")
        for model_name, group in predictions.groupby("model", sort=False)
    }
    for model_name in EXPECTED_MODELS:
        if model_name not in model_by_date or set(model_by_date[model_name].index) != set(reference_dates):
            raise ValueError("All three models must have predictions for the same dates.")

    cost_rate = transaction_cost_bps / 10_000
    rows = []
    for prediction_position in range(0, len(reference_dates), horizon):
        signal_date = reference_dates[prediction_position]
        market_position = date_positions.get(signal_date)
        if market_position is None or market_position + horizon >= len(prices):
            continue
        entry_position = market_position + 1
        exit_position = market_position + horizon
        entry_price = float(prices.iloc[entry_position]["Open"])
        exit_price = float(prices.iloc[exit_position]["Close"])
        if entry_price <= 0 or exit_price <= 0:
            continue

        entry_date = prices.iloc[entry_position]["Date"]
        exit_date = prices.iloc[exit_position]["Date"]
        long_gross_return = exit_price / entry_price - 1
        benchmark_return = (1 + long_gross_return) * (1 - cost_rate) - 1

        for model_name in EXPECTED_MODELS:
            signal = int(model_by_date[model_name].loc[signal_date, "predicted"])
            # Both positions use the same entry notional in the quote currency.
            gross_strategy_return = long_gross_return if signal == 1 else -long_gross_return
            strategy_return = (1 + gross_strategy_return) * (1 - cost_rate) - 1
            rows.append(
                {
                    "model": model_name,
                    "signal_date": signal_date,
                    "entry_date": entry_date,
                    "exit_date": exit_date,
                    "signal": signal,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "strategy_return": strategy_return,
                    "buy_hold_return": benchmark_return,
                }
            )

    trades = pd.DataFrame(rows)
    if trades.empty:
        raise ValueError("No complete non-overlapping trades fit inside the out-of-sample period.")
    return trades


def circular_block_bootstrap_ci(
    paired_differences: np.ndarray,
    repetitions: int = 5000,
    confidence: float = 0.95,
    seed: int = RANDOM_STATE,
) -> tuple[float, float, int]:
    """Percentile CI for mean paired excess return using circular blocks of trades."""
    values = np.asarray(paired_differences, dtype=float)
    values = values[np.isfinite(values)]
    count = len(values)
    if count == 0:
        return np.nan, np.nan, 0
    if repetitions < 100:
        raise ValueError("Use at least 100 bootstrap repetitions.")
    block_length = max(1, int(math.ceil(math.sqrt(count))))
    rng = np.random.default_rng(seed)
    block_offsets = np.arange(block_length)
    bootstrap_means = np.empty(repetitions, dtype=float)
    blocks_needed = math.ceil(count / block_length)
    for iteration in range(repetitions):
        starts = rng.integers(0, count, size=blocks_needed)
        sampled_indices = np.concatenate([(start + block_offsets) % count for start in starts])[:count]
        bootstrap_means[iteration] = values[sampled_indices].mean()
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(bootstrap_means, [tail, 1 - tail])
    return float(lower), float(upper), block_length


def summarize_trade_returns(returns: pd.Series, horizon: int) -> dict[str, float]:
    values = returns.astype(float).to_numpy()
    equity = np.concatenate([[1.0], np.cumprod(1 + values)])
    peak = np.maximum.accumulate(equity)
    drawdown = equity / peak - 1
    volatility = np.std(values, ddof=1) if len(values) > 1 else np.nan
    sharpe = (
        np.mean(values) / volatility * np.sqrt(252 / horizon)
        if len(values) > 1 and volatility > 0
        else np.nan
    )
    return {
        "cumulative_return": float(equity[-1] - 1),
        "annualized_sharpe": float(sharpe),
        "max_drawdown": float(np.min(drawdown)),
        "n_trades": int(len(values)),
    }


def evaluate_trades(
    trades: pd.DataFrame,
    horizon: int,
    bootstrap_repetitions: int = 5000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    equity_rows = []
    for model_name in EXPECTED_MODELS:
        subset = trades[trades["model"] == model_name].sort_values("signal_date").copy()
        strategy_stats = summarize_trade_returns(subset["strategy_return"], horizon)
        baseline_stats = summarize_trade_returns(subset["buy_hold_return"], horizon)
        differences = (subset["strategy_return"] - subset["buy_hold_return"]).to_numpy()
        ci_low, ci_high, block_length = circular_block_bootstrap_ci(
            differences,
            repetitions=bootstrap_repetitions,
            seed=RANDOM_STATE,
        )
        summary_rows.append(
            {
                "model": model_name,
                **{f"strategy_{key}": value for key, value in strategy_stats.items()},
                "buy_hold_cumulative_return": baseline_stats["cumulative_return"],
                "buy_hold_annualized_sharpe": baseline_stats["annualized_sharpe"],
                "buy_hold_max_drawdown": baseline_stats["max_drawdown"],
                "mean_paired_excess_return": float(np.mean(differences)),
                "excess_return_ci_95_low": ci_low,
                "excess_return_ci_95_high": ci_high,
                "ci_excludes_zero": bool(ci_low > 0 or ci_high < 0) if np.isfinite(ci_low) else False,
                "bootstrap_block_length_trades": block_length,
                "bootstrap_repetitions": bootstrap_repetitions,
            }
        )

        for subset_name, column in [("strategy", "strategy_return"), ("buy_hold", "buy_hold_return")]:
            curve = np.concatenate([[1.0], np.cumprod(1 + subset[column].astype(float).to_numpy())])
            curve_dates = [subset["signal_date"].iloc[0]] + subset["exit_date"].tolist()
            equity_rows.extend(
                {"model": model_name, "series": subset_name, "date": date, "equity": float(value)}
                for date, value in zip(curve_dates, curve)
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(equity_rows)


def plot_classification(metrics: pd.DataFrame, confusion: pd.DataFrame, output_dir: Path) -> None:
    metric_columns = ["accuracy", "precision_up", "recall_up", "f1_up", "roc_auc"]
    plot_data = metrics.set_index("model")[metric_columns]
    ax = plot_data.plot(kind="bar", figsize=(10, 5), ylim=(0, 1), rot=0)
    ax.set_ylabel("Score")
    ax.set_title("Out-of-sample classification metrics")
    ax.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "classification_metrics.png", dpi=180)
    plt.close()

    fig, axes = plt.subplots(1, len(EXPECTED_MODELS), figsize=(12, 4))
    for axis, model_name in zip(axes, EXPECTED_MODELS):
        matrix_rows = confusion[confusion["model"] == model_name]
        matrix = np.zeros((2, 2), dtype=int)
        label_index = {"down_or_flat": 0, "up": 1}
        for _, row in matrix_rows.iterrows():
            matrix[label_index[row["actual"]], label_index[row["predicted"]]] = int(row["count"])
        color_max = int(confusion["count"].max())
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=color_max)
        axis.set_title(model_name)
        axis.set_xticks([0, 1], ["Down/flat", "Up"])
        axis.set_yticks([0, 1], ["Down/flat", "Up"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        for row_index in range(2):
            for column_index in range(2):
                count = matrix[row_index, column_index]
                label_color = "white" if count > 0.6 * color_max else "black"
                axis.text(column_index, row_index, str(count), color=label_color, ha="center", va="center")
    fig.suptitle("Out-of-sample confusion matrices")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=180)
    plt.close(fig)


def plot_equity_curves(equity: pd.DataFrame, output_dir: Path) -> None:
    fig, axis = plt.subplots(figsize=(10, 5))
    benchmark = equity[(equity["model"] == EXPECTED_MODELS[0]) & (equity["series"] == "buy_hold")]
    axis.plot(benchmark["date"], benchmark["equity"], color="0.35", linestyle="--", label="Matched long-only benchmark")
    for model_name in EXPECTED_MODELS:
        strategy = equity[(equity["model"] == model_name) & (equity["series"] == "strategy")]
        axis.plot(strategy["date"], strategy["equity"], label=model_name)
    axis.set_title("Walk-forward out-of-sample equity curves")
    axis.set_xlabel("Date")
    axis.set_ylabel("Growth of 1 unit of capital")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "strategy_equity.png", dpi=180)
    plt.close(fig)


def plot_feature_selection(selection_path: Path, output_dir: Path) -> None:
    if not selection_path.exists():
        return
    selection = pd.read_csv(selection_path)
    if not {"feature", "selected"}.issubset(selection.columns):
        return
    frequency = selection.groupby("feature")["selected"].mean().sort_values(ascending=False).head(15).sort_values()
    fig, axis = plt.subplots(figsize=(8, 6))
    axis.barh(frequency.index, frequency.values, color="#3b82a0")
    axis.set_xlim(0, 1)
    axis.set_xlabel("Share of walk-forward folds selected")
    axis.set_title("XGBoost RFE feature selection frequency")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "feature_selection_frequency.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default="outputs/oof_predictions.csv", help="CSV produced by train.py.")
    parser.add_argument("--market-data", default="data/raw/eurusd_daily.csv", help="Clean OHLCV CSV produced by data_pipeline.py.")
    parser.add_argument("--feature-selection", default="outputs/feature_selection.csv", help="RFE rank CSV produced by train.py.")
    parser.add_argument("--output-dir", default="outputs", help="Where tables and figures are saved.")
    parser.add_argument("--horizon", type=int, default=5, help="Candles per label and simulated holding period.")
    parser.add_argument("--transaction-cost-bps", type=float, default=0.0, help="Round-trip cost in basis points per trade; 0 is frictionless.")
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000, help="Circular block-bootstrap draws for each model.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(args.predictions, parse_dates=["Date"])
    required = {"Date", "fold", "model", "actual", "predicted", "probability_up", "forward_return", "horizon"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")
    if predictions["horizon"].nunique() != 1 or int(predictions["horizon"].iloc[0]) != args.horizon:
        raise ValueError("--horizon must match the horizon used to build and train the feature dataset.")
    prices = load_market_data(args.market_data)

    class_metrics, confusion = classification_summary(predictions)
    trades = make_trade_table(predictions, prices, args.horizon, args.transaction_cost_bps)
    strategy_metrics, equity = evaluate_trades(
        trades, args.horizon, bootstrap_repetitions=args.bootstrap_repetitions
    )
    combined = class_metrics.merge(strategy_metrics, on="model", validate="one_to_one")

    class_metrics.to_csv(output_dir / "classification_metrics.csv", index=False)
    confusion.to_csv(output_dir / "confusion_matrix.csv", index=False)
    trades.to_csv(output_dir / "strategy_trades.csv", index=False, date_format="%Y-%m-%d")
    strategy_metrics.to_csv(output_dir / "strategy_metrics.csv", index=False)
    combined.to_csv(output_dir / "model_comparison.csv", index=False)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "package_versions": {
            name: version(name)
            for name in ["numpy", "pandas", "scikit-learn", "xgboost", "yfinance", "matplotlib"]
        },
        "predictions_file": str(Path(args.predictions).resolve()),
        "predictions_sha256": hashlib.sha256(Path(args.predictions).read_bytes()).hexdigest(),
        "market_data_file": str(Path(args.market_data).resolve()),
        "market_data_sha256": hashlib.sha256(Path(args.market_data).read_bytes()).hexdigest(),
        "horizon": args.horizon,
        "transaction_cost_bps_round_trip": args.transaction_cost_bps,
        "return_convention": "Signed EUR/USD price return on USD entry notional",
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "bootstrap_confidence": 0.95,
        "bootstrap_seed": RANDOM_STATE,
    }
    metadata_path = output_dir / "evaluation_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    plot_classification(class_metrics, confusion, output_dir)
    plot_equity_curves(equity, output_dir)
    plot_feature_selection(Path(args.feature_selection), output_dir)

    print(f"Saved evaluation tables and figures to {output_dir}")
    print(f"Saved evaluation provenance to {metadata_path}")
    print(combined[["model", "accuracy", "f1_up", "strategy_cumulative_return", "strategy_annualized_sharpe", "strategy_max_drawdown"]].to_string(index=False))


if __name__ == "__main__":
    main()
