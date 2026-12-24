"""Train three classifiers with expanding-window, purged walk-forward validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import select_features_with_xgb_rfe


RANDOM_STATE = 42
NON_FEATURE_COLUMNS = {"target", "forward_return", "horizon"}
MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost"]


def make_models() -> dict[str, object]:
    """Return fresh, fixed-parameter models for one validation fold."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            importance_type="gain",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
    }


def expanding_window_splits(
    sample_count: int,
    horizon: int,
    n_splits: int = 5,
    initial_train_fraction: float = 0.60,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Create sequential test blocks and purge training labels crossing each boundary."""
    if n_splits < 1:
        raise ValueError("n_splits must be at least 1")
    if not 0.2 <= initial_train_fraction < 0.95:
        raise ValueError("initial_train_fraction must be between 0.20 and 0.95")

    first_test = int(sample_count * initial_train_fraction)
    if sample_count - first_test < n_splits:
        raise ValueError("Not enough out-of-sample rows for the requested number of splits.")
    boundaries = np.linspace(first_test, sample_count, n_splits + 1, dtype=int)

    splits = []
    for fold, (test_start, test_stop) in enumerate(zip(boundaries[:-1], boundaries[1:]), start=1):
        # A training row's N-candle label must be fully known before the test begins.
        train_stop = test_start - horizon
        if train_stop <= 1:
            raise ValueError("The horizon leaves too little training data; reduce it or use more history.")
        train_indices = np.arange(0, train_stop)
        test_indices = np.arange(test_start, test_stop)
        splits.append((fold, train_indices, test_indices))
    return splits


def train_walk_forward(
    data: pd.DataFrame,
    n_splits: int = 5,
    initial_train_fraction: float = 0.60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit fold-local feature selection and models, returning OOF predictions and RFE ranks."""
    data = data.sort_values("Date").reset_index(drop=True).copy()
    if "horizon" not in data or data["horizon"].nunique() != 1:
        raise ValueError("Feature data must contain one consistent 'horizon' value.")
    horizon = int(data["horizon"].iloc[0])
    reserved_columns = NON_FEATURE_COLUMNS | {"Date"}
    feature_columns = [column for column in data.columns if column not in reserved_columns]
    if not feature_columns:
        raise ValueError("No feature columns found in the input dataset.")

    x = data[feature_columns].apply(pd.to_numeric, errors="coerce")
    y = data["target"].astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must use binary labels 0 and 1.")

    predictions = []
    selections = []
    splits = expanding_window_splits(
        len(data), horizon, n_splits=n_splits, initial_train_fraction=initial_train_fraction
    )

    for fold, train_indices, test_indices in splits:
        x_train = x.iloc[train_indices]
        y_train = y.iloc[train_indices]
        x_test = x.iloc[test_indices]
        y_test = y.iloc[test_indices]
        if y_train.nunique() < 2:
            raise ValueError(f"Fold {fold} training data contains only one target class.")

        selected_features, rfe_ranks = select_features_with_xgb_rfe(x_train, y_train)
        for feature, rank, selected in zip(feature_columns, rfe_ranks, [rank == 1 for rank in rfe_ranks]):
            selections.append(
                {"fold": fold, "feature": feature, "rfe_rank": int(rank), "selected": bool(selected)}
            )

        print(
            f"Fold {fold}/{n_splits}: train through {data.loc[train_indices[-1], 'Date']:%Y-%m-%d}; "
            f"test {data.loc[test_indices[0], 'Date']:%Y-%m-%d} to "
            f"{data.loc[test_indices[-1], 'Date']:%Y-%m-%d}; "
            f"selected {len(selected_features)}/{len(feature_columns)} features"
        )

        for model_name, model in make_models().items():
            model.fit(x_train[selected_features], y_train)
            probability_up = model.predict_proba(x_test[selected_features])[:, 1]
            predicted = (probability_up >= 0.5).astype(int)
            fold_result = pd.DataFrame(
                {
                    "Date": data.loc[test_indices, "Date"].to_numpy(),
                    "fold": fold,
                    "model": model_name,
                    "actual": y_test.to_numpy(),
                    "predicted": predicted,
                    "probability_up": probability_up,
                    "forward_return": data.loc[test_indices, "forward_return"].to_numpy(),
                    "horizon": horizon,
                }
            )
            predictions.append(fold_result)

    prediction_frame = pd.concat(predictions, ignore_index=True)
    selection_frame = pd.DataFrame(selections)
    return prediction_frame, selection_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/features_h5.csv", help="Labeled feature CSV.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for out-of-fold predictions and RFE ranks.")
    parser.add_argument("--splits", type=int, default=5, help="Number of chronological test windows.")
    parser.add_argument("--initial-train-fraction", type=float, default=0.60, help="Share of rows before the first test window.")
    args = parser.parse_args()

    data = pd.read_csv(args.data, parse_dates=["Date"])
    required = {"Date", "target", "forward_return", "horizon"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")
    if data.isna().any().any():
        raise ValueError("Input feature CSV contains missing values; regenerate it with features.py.")
    reserved_columns = NON_FEATURE_COLUMNS | {"Date"}
    feature_columns = [column for column in data.columns if column not in reserved_columns]

    predictions, selections = train_walk_forward(
        data, n_splits=args.splits, initial_train_fraction=args.initial_train_fraction
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "oof_predictions.csv"
    selection_path = output_dir / "feature_selection.csv"
    predictions.to_csv(prediction_path, index=False, date_format="%Y-%m-%d")
    selections.to_csv(selection_path, index=False)
    package_names = ["numpy", "pandas", "scikit-learn", "xgboost", "yfinance", "matplotlib"]
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "package_versions": {name: version(name) for name in package_names},
        "input_feature_file": str(Path(args.data).resolve()),
        "input_feature_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "date_start": data["Date"].min().date().isoformat(),
        "date_end": data["Date"].max().date().isoformat(),
        "rows": int(len(data)),
        "feature_columns": feature_columns,
        "horizon": int(data["horizon"].iloc[0]),
        "n_splits": args.splits,
        "initial_train_fraction": args.initial_train_fraction,
        "random_state": RANDOM_STATE,
        "feature_selection": "XGBoost gain-based RFE fitted within each training fold; step=2; retain half (minimum 5 when available)",
        "models": MODEL_NAMES,
    }
    metadata_path = output_dir / "training_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(predictions):,} out-of-fold predictions to {prediction_path}")
    print(f"Saved fold-local XGBoost RFE ranks to {selection_path}")
    print(f"Saved experiment provenance to {metadata_path}")


if __name__ == "__main__":
    main()
