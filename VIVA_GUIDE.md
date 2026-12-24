# EUR/USD viva guide

**Team timing for a 10-minute viva demo.** Member 1 opens and explains the data (1½ minutes). Member 2 explains features and labels (1½ minutes). Member 3 explains training and prediction (4 minutes). Member 4 walks through the backtest and closes (3 minutes). Keep the questions below for the examiner’s follow-up.

## Set up and start the demo

1. Open the `forex-trend-prediction` folder in your editor. On the original project machine, these PowerShell commands take you to the project and check the installed Python version.

   ```powershell
   Set-Location -LiteralPath 'D:\7TH SEMESTER\AI\project\forex-trend-prediction'
   .\.venv\Scripts\python.exe --version
   ```

   If you are presenting on another machine, extract the ZIP first and use its `forex-trend-prediction` folder. Install the dependencies before the viva using the [README](README.md). The project was verified with Python 3.14.10 on Windows.

2. Open the [report PDF](../EURUSD_Direction_Prediction_Research_Paper.pdf) to page 1. On the project machine it is next to the project folder. The shared ZIP also includes a copy under `report/`. Put these tabs or windows in order.

   | Presenter | Keep open |
   | --- | --- |
   | Member 1 | [`data_pipeline.py`](data_pipeline.py) and [`data/raw/eurusd_daily.csv`](data/raw/eurusd_daily.csv) |
   | Member 2 | [`features.py`](features.py) and [`data/processed/features_h5.csv`](data/processed/features_h5.csv) |
   | Member 3 | [`train.py`](train.py), [`oof_predictions.csv`](outputs/oof_predictions.csv), and the [classification chart](outputs/classification_metrics.png) |
   | Member 4 | [`evaluate.py`](evaluate.py), [`strategy_trades.csv`](outputs/strategy_trades.csv), and the [strategy equity chart](outputs/strategy_equity.png) |

3. Present the pipeline and saved charts as the visual demo. The project runs through PowerShell and saves CSVs and PNGs. Use the four saved charts as a dashboard-style walkthrough. The report presents the same main results in print form.

   ```powershell
   Invoke-Item .\outputs\classification_metrics.png
   Invoke-Item .\outputs\confusion_matrices.png
   Invoke-Item .\outputs\feature_selection_frequency.png
   Invoke-Item .\outputs\strategy_equity.png
   ```

4. Start with the report title. Member 1 introduces the research question, then each speaker shows the output the next speaker uses. If the examiner wants code to run live, use the replay below. If time is tight, demonstrate the saved run and show one prediction row and one trade row.

### Optional live replay from the saved dataset

Set up the temporary output paths first. Member 2 can run feature generation, Member 3 can run training, and Member 4 can run evaluation. Wait for each command to finish before starting the next. The script uses the archived prices and writes a separate set of outputs.

```powershell
$python = '.\.venv\Scripts\python.exe'
$run = Join-Path ([System.IO.Path]::GetTempPath()) ('eurusd-viva-' + [Guid]::NewGuid().ToString('N'))
$features = Join-Path $run 'features_h5.csv'
$results = Join-Path $run 'outputs'

# Member 2 produces the labeled observations.
& $python -B features.py --input data/raw/eurusd_daily.csv --horizon 5 --output $features

# Member 3 trains the three models in five folds.
& $python -B train.py --data $features --splits 5 --initial-train-fraction 0.60 --output-dir $results

# Member 4 scores the predictions and simulates the trades.
& $python -B evaluate.py --predictions (Join-Path $results 'oof_predictions.csv') --feature-selection (Join-Path $results 'feature_selection.csv') --market-data data/raw/eurusd_daily.csv --output-dir $results --horizon 5 --transaction-cost-bps 0

Invoke-Item (Join-Path $results 'strategy_equity.png')
```

If asked to demonstrate just the training step, set `$features = 'data/processed/features_h5.csv'` and run the Member 3 command after defining `$python`, `$run`, and `$results`. Show one or two `Fold` lines in the terminal. Keep the archived charts open while the command runs.

## Member 1 — Opening, source and cleaning

### Say this

> Our project asks whether we can predict if EUR/USD will close higher five daily candles from now. We compare three models and evaluate their predictions in time order. Then we simulate how those predictions would have performed under one set of trading rules.
>
> The input is daily EUR/USD data from Yahoo Finance under the ticker `EURUSD=X`. The archived file contains 5,843 clean daily bars. Each row has a date and the open, high, low, and close. Volume is present in the source schema, but it is unavailable or zero in this snapshot, so the models use the price columns. The data pipeline sorts dates, removes duplicates and invalid bars, and excludes the download-day bar because it may still be incomplete.
>
> This CSV is the input to our feature and label stage. [Member 2] will show how a price row becomes a training example.

### Show this

1. [`data_pipeline.py`](data_pipeline.py) near line 43 (`clean_ohlcv`). Point to duplicate-date removal and price validity checks. If asked about downloading, jump to `download_daily_data` near line 97.
2. [`eurusd_daily.csv`](data/raw/eurusd_daily.csv). Show the headers and a few rows. The [snapshot metadata](data/raw/eurusd_daily.metadata.json) records the ticker, interval, date range, and file hash.

### Prepare for these questions

| Question | Answer |
| --- | --- |
| Why EUR/USD and daily data? | We scoped the experiment to one currency pair and daily history. That gives a consistent set of prices over many years and lets us compare the models on a single well-defined task. |
| Why exclude the download-day bar? | Its close may still change. The archived experiment uses bars before the download date. |
| Why skip volume? | The archived spot FX feed gives unavailable or zero volume. Treating it as useful trading activity would misrepresent the data. |
| Can someone repeat the experiment without Yahoo? | Yes. The project includes the exact cleaned snapshot used for the report. A fresh download is optional. |

## Member 2 — Features and labels

### Say this

> A feature is information we can calculate by the time we make the forecast. We build 23 features from prices available through the current candle, including recent returns, momentum indicators such as RSI and MACD, measures of volatility, and moving average spreads.
>
> The label is the outcome we check later. If today’s close is 1.1000 and the close five observed candles later is 1.1100, the label is 1 for up. If the future close is equal or lower, the label is 0 for down or flat. We calculate the future return for labeling and evaluation. The training script explicitly removes it from the model inputs.
>
> The earliest rows need enough history for the indicators and the final five rows lack a future close. After dropping unusable rows, we have 5,775 labeled examples. [Member 3] will show how we train and test on those rows.

### Show this

1. [`features.py`](features.py) near lines 90–104. Point out lagged returns and trailing volatility. Scroll to the end of `make_features` for the future close and `target`.
2. [`features_h5.csv`](data/processed/features_h5.csv). Point to `return_5`, `realized_volatility_10`, `rsi_14`, and `target`. These represent a recent move, recent variability, momentum, and the outcome respectively.

### Prepare for these questions

| Question | Answer |
| --- | --- |
| What does `return_5` mean? | The percentage change from five observed candles earlier to the current close. The label looks forward from the current close by five candles. |
| Can the pipeline use today's close? | Yes. The forecast is made after today's bar closes. The simulated entry comes at the next observed candle's open. |
| Why drop the first and last rows? | The first rows lack enough history for some indicators. The final five lack the price needed for the forward label. |
| Why five candles? | It defines the horizon for this experiment. The study has no comparison establishing an optimal horizon. |
| How do you know the predictors are causal in time? | An automated test changes later prices and checks that earlier feature values stay the same. This only checks time alignment. It does not imply economic causation. |

## Member 3 — Your section on training and validation

**Remember the sequence.** Split by time, purge five rows, select features on training data, fit fresh models, then save unseen predictions.

### A. Explain the split and purge first (about 90 seconds)

Open [`train.py`](train.py) near lines 62–88. Point at `first_test`, `boundaries`, `train_stop`, and the two calls to `np.arange`.

> My section takes the labeled feature table and produces predictions on dates the models did not train on. We sort by date. The oldest 60% of the 5,775 rows is the initial candidate training history. The remaining 2,310 rows form five consecutive blocks of 462. After each test block, the next fold uses more past history. That is why it is called an expanding window.
>
> There is one extra step because our label looks five candles forward. Suppose the first test row is at index 3,465. A candidate training row at 3,460 can use the first test close to form its label. We remove training rows 3,460 through 3,464 and keep rows through 3,459. In the code, `train_stop = test_start - horizon`, and `np.arange` excludes its stop value. We apply this rule at all five boundaries.

Use this if the examiner asks you to draw it. The example assumes consecutive observed candles. If feature rows are missing, removing five candidate rows still gives a conservative buffer.

```text
Last retained row  |  Five purged rows           |  First test row
       3459        |  3460 3461 3462 3463 3464  |       3465
Target ends by 3464|  Targets may reach testing |  Prediction starts here
```

### B. Explain how models learn within each fold (about 90 seconds)

Jump to [`train.py`](train.py) near lines 117–153. Show the training and test slices first, then `select_features_with_xgb_rfe`, then the `model.fit` loop. `make_models` near line 29 shows the three estimators and the scaler.

> Inside a fold we separate the training rows from the test rows. The training inputs omit the date, target, forward return, and horizon. An XGBoost selector ranks the predictors using split gain, which reflects how much the splits reduced the training objective. Recursive feature elimination removes lower-ranked features in rounds until 12 remain. I can point to the call that passes only `x_train` and `y_train`. All three classifiers receive the same 12 features in that fold.
>
> Logistic Regression gives us a linear probability model. We standardize its inputs inside its training pipeline. Random Forest averages many randomized trees. XGBoost builds trees in sequence to improve the model's objective. We create fresh model instances for every fold and use fixed settings. Once trained, each classifier estimates the probability of up on the test rows. A score of at least 0.50 becomes an up prediction.

The important line is `model.fit(x_train[selected_features], y_train)`. The next line applies the trained model to `x_test`. The code reads `y_test` to store the observed outcome and compare it with the prediction. It never passes `y_test` into fitting or feature selection.

### C. Show one prediction and the result (about 60 seconds)

Open [`oof_predictions.csv`](outputs/oof_predictions.csv). Use the first row. For 2017-10-23 in fold 1, Logistic Regression assigned about **0.531** probability to up, so `predicted = 1`. The later outcome was `actual = 0`. Then show the [classification chart](outputs/classification_metrics.png).

> This first row is a useful example because the model gets it wrong. It scores the up class at about 0.531, which clears our 0.50 cutoff. The later close gives the actual label of 0. That error stays in the evaluation.
>
> We scored 2,310 held-out predictions per model. Logistic Regression led at 61.99% accuracy and 0.652 ROC AUC. XGBoost reached 56.54% and Random Forest 56.06%. On the same held-out dates, always reporting the most common actual class would get 51.47%. That gives a reference point. We did not test a statistical difference between model accuracies or isolate why Logistic Regression ranked first.
>
> These predictions are the input to the final stage. [Member 4] will show which forecasts become trades and how we assess the trading results.

### Questions you should be able to answer

| Question | What to say |
| --- | --- |
| Why not shuffle or use random k-fold? | A shuffled split mixes late and early dates. We want the model to learn only from history that would have been available before each test block. |
| Why purge if you already split in date order? | Splitting by the date of the feature row does not account for when its future label becomes known. The five-row purge ensures retained labels mature before testing begins. |
| Why are older test blocks allowed in later training folds? | Once time moves on, those observations are past data. They can enter a later fold's training set after their labels are available. We still purge the boundary of that later fold. Each date is scored once per model by the fold that holds it out. |
| Do you refit the model every day? | The project fits each model once per fold and uses it for that fold's entire test block. The inputs update by date, while the trained model stays fixed inside the block. |
| Why fit the scaler on training rows only? | A scaler estimates means and scales. Using test values to estimate them gives the model information about the test distribution. Here the Logistic Regression pipeline learns scaling parameters during `fit` on training rows. |
| Did you tune the models on the test folds? | The comparison uses fixed parameters. A follow-up that tunes parameters would need separate chronological validation inside the training history. |
| Why use an XGBoost selector for all three models? | It gives a common feature set within each fold. The choice can favor features useful to trees. We did not compare with every model's own selector or with all 23 features, so we cannot attribute the results to RFE itself. |
| How does Random Forest differ from XGBoost? | Random Forest builds many trees with randomized data and feature choices, then averages them. XGBoost adds trees in sequence to improve an objective. Both can form nonlinear rules. |
| Why did Logistic Regression win? | It had the highest measured scores under this setup. A simpler decision boundary may have been less sensitive to noise. We did not isolate the cause or establish that it will rank first on other data. |
| What is the difference between accuracy, F1, and AUC? | Accuracy is the fraction of correct labels at the cutoff. Up-class F1 balances precision and recall for up predictions. AUC compares how the scores rank actual up versus down or flat cases across possible cutoffs. |
| What does AUC 0.652 mean here? | Across pooled test predictions, a randomly chosen up case scores higher than a randomly chosen down or flat case about 65.2% of the time, counting ties as half. It is a ranking measure. |
| Where does 61.99% come from? | Logistic Regression got 718 down or flat cases and 714 up cases right. `(718 + 714) / 2310 = 61.99%`. Use the Logistic Regression panel in the [confusion matrices](outputs/confusion_matrices.png). |
| Which are the false positives and false negatives? | Up is the positive class. Logistic Regression predicted up on 471 down or flat dates, giving 471 false positives. It predicted down or flat on 407 up dates, giving 407 false negatives. |
| Is 51.47% a trained model? | It is the observed majority-class rate on the held-out dates. There are 1,189 actual down or flat labels out of 2,310. The reference says how an always-down-or-flat forecast scores on that sample. |
| What files come out of training? | `oof_predictions.csv` has one prediction per model per test date, for 6,930 rows total. `feature_selection.csv` lists selections and ranks by fold. `training_metadata.json` records settings and provenance. |

**If you lose your place,** point to the code and say, “This is what we keep before the test starts. This is where selection and fitting use those rows. This is where the fitted model first sees the test features.”

## Member 4 — Backtest, uncertainty and closing

### Say this

> We use every fifth prediction so positions do not overlap. The prediction is available after the current close. A trade opens at the next candle's open and exits at the fifth candle's close. Up goes long. Down or flat goes short. The comparison strategy goes long on those same dates. There are 462 trades for each model.
>
> On the chart, capital starts at one unit. Logistic Regression ended at about 1.1134 units, an 11.34% cumulative return before costs. The matched long benchmark returned −11.26%. Random Forest and XGBoost both had negative cumulative returns.
>
> We compared each strategy trade with the matched long trade. For Logistic Regression, the 95% interval for average excess return was about −6.28 to +16.37 basis points per trade. It includes zero, and so do the intervals for the other models. Our conclusion is that Logistic Regression classified direction best on these test dates, while evidence for a positive trading advantage remains inconclusive.

### Show this

1. [`evaluate.py`](evaluate.py) near lines 82–150 and [`strategy_trades.csv`](outputs/strategy_trades.csv). Point to one strategy row with its signal date, next-open entry date, exit date, and both returns. For uncertainty, jump to `circular_block_bootstrap_ci` near line 158.
2. [Strategy equity](outputs/strategy_equity.png). Point to the common starting value, Logistic Regression's blue line, and the dashed long benchmark. Use Table III and the paragraph after Figure 3 on page 3 of the [report](../EURUSD_Direction_Prediction_Research_Paper.pdf) for the return, drawdown, and interval.

### Prepare for these questions

| Question | Answer |
| --- | --- |
| Why enter at the next open? | The signal is computed from the current closing bar. The backtest uses the next observed open as the entry price. |
| Why are there 462 trades if there were 2,310 predictions? | We use every fifth prediction so positions do not overlap. The classification stage scores all 2,310 dates per model. |
| What is the benchmark? | It takes a long position on each of the same trade windows. It controls for the market moves over the dates the strategies were exposed. |
| What does the confidence interval measure? | It estimates uncertainty about the average paired excess return per trade. We resample blocks of 22 neighboring trades with 5,000 repetitions to retain some short-range dependence. |
| Why isn't the trading result proof of an edge? | The zero-cost result is one compounded historical path. The interval for average excess return spans zero, and actual trading would also face spreads, slippage, and financing costs. |
| Why can accuracy and return differ? | Accuracy counts correct calls equally. Return depends on how large each move is. Also, the label compares two closes, while the entry comes at the next open. |
| What do Sharpe and drawdown add? | The Sharpe ratio accounts for variability in returns. Maximum drawdown records the largest loss from an earlier equity peak. Logistic Regression had an annualized Sharpe of 0.207 and a maximum drawdown of 15.17%. |

## Last rehearsal

- Each member should be able to state the input they receive and the output they hand to the next person.
- Rehearse the order once with the saved files and once with the optional replay if time allows.
- Your strongest points as Member 3 are the five-row purge, selection only on training data, and the difference between a saved probability and the eventual outcome.

