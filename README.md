# EUR/USD Trend Predictor

A browser dashboard for testing whether technical indicators can predict if EUR/USD will close higher **five daily candles ahead**. Compare Logistic Regression, Random Forest, and XGBoost across the same dates and see how their signals performed in a historical backtest.

[Research paper (PDF)](report/EURUSD_Direction_Prediction_Research_Paper.pdf) · [Model results (CSV)](outputs/model_comparison.csv) · [Run locally](#run-locally) · [How it works](#how-it-works)

## Dashboard

![EUR/USD dashboard with experiment controls, 61.99% best accuracy, a strategy equity chart, and a three-model comparison table](docs/screenshots/dashboard-overview.png)

The dashboard opens with the archived results. Browse **Strategy equity**, **Classification**, **Confusion matrices**, or **Feature selection**. Select a chart to open it full-size, or use **Download CSV** to export the comparison.

<details>
<summary>See the Classification view</summary>

![Classification view comparing accuracy, precision, recall, F1, and ROC AUC across the three models](docs/screenshots/dashboard-classification.png)

</details>

## Run locally

The project was verified with **Python 3.14.10** on Windows. In PowerShell, run the following commands.

```powershell
git clone https://github.com/Rahim36712/Ai_based_forex_trend_predictor.git
cd Ai_based_forex_trend_predictor
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The dashboard opens in your browser. Select **Archived report data** and click **Run experiment** to rebuild the features, retrain the models, and regenerate the charts from the included snapshot. Choose **Fresh Yahoo Finance download** to use updated prices. Fresh runs need an internet connection and can give different results.

Dashboard runs use temporary storage. Download the comparison CSV to keep it, then press `Ctrl+C` in PowerShell to stop the server.

## Archived results

| Model | Test accuracy | Up-class F1 | ROC AUC | Backtest return |
| --- | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **61.99%** | **0.619** | **0.652** | **+11.34%** |
| Random Forest | 56.06% | 0.551 | 0.579 | −8.43% |
| XGBoost | 56.54% | 0.566 | 0.592 | −7.02% |
| Observed majority class | 51.47% | | | |

Each model produced **2,310 out-of-sample predictions** and **462 simulated trades**. The matched long benchmark returned −11.26%. The backtest used zero transaction costs. All three models' 95% bootstrap intervals for mean excess return included zero, leaving the trading advantage inconclusive. The [full comparison](outputs/model_comparison.csv) includes drawdown, Sharpe, and the confidence intervals.

## How it works

1. **Prepare daily prices.** Start with 5,843 cleaned Yahoo Finance `EURUSD=X` candles. The archive covers December 2003 through December 2026.
2. **Build features and labels.** Calculate 23 trailing indicators from open, high, low, and close prices. Label a row **up** when the close five observed candles ahead is higher, and **down or flat** otherwise.
3. **Train and test in time order.** Start with the oldest 60% of the labeled data and evaluate across five expanding-window folds. Before each test block, purge the five training rows whose labels would use test-period prices. Fit recursive feature elimination within each training fold and use the same 12 selected features for all three models.
4. **Backtest held-out signals.** Use every fifth prediction to avoid overlapping positions. Enter at the next candle's open and exit at the fifth candle's close. Compare with a long position using the same entry and exit dates. Estimate uncertainty with a circular moving-block bootstrap.

## Reproduce the results from the command line

These commands use the included snapshot and write a fresh replay to a temporary directory.

```powershell
$python = '.\.venv\Scripts\python.exe'
$run = Join-Path ([System.IO.Path]::GetTempPath()) ("eurusd-replay-" + [Guid]::NewGuid().ToString('N'))
$features = Join-Path $run 'features_h5.csv'
$outputs = Join-Path $run 'outputs'

& $python -B features.py --horizon 5 --output $features
& $python -B train.py --data $features --splits 5 --initial-train-fraction 0.60 --output-dir $outputs
& $python -B evaluate.py --predictions (Join-Path $outputs 'oof_predictions.csv') --feature-selection (Join-Path $outputs 'feature_selection.csv') --output-dir $outputs --horizon 5 --transaction-cost-bps 0 --bootstrap-repetitions 5000
```

Run the automated checks with the following command.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

## Repository guide

| Path | Contents |
| --- | --- |
| [`main.py`](main.py) | Local web dashboard and experiment runner |
| [`data_pipeline.py`](data_pipeline.py), [`features.py`](features.py) | Price collection, cleaning, indicators, and labels |
| [`train.py`](train.py), [`evaluate.py`](evaluate.py) | Walk-forward training, metrics, backtests, and charts |
| [`data/`](data/) | Archived prices, download provenance, and labeled feature matrix |
| [`outputs/`](outputs/) | Archived predictions, trades, tables, charts, and run metadata |
| [`report/`](report/) | CS-272 research paper in PDF and Word formats |
| [`tests/`](tests/) | Checks for data cleaning, label alignment, feature timing, fold boundaries, and trade execution |
