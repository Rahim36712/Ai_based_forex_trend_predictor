"""Open a local dashboard for the EUR/USD experiment."""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
ARCHIVED_PRICES = ROOT / "data" / "raw" / "eurusd_daily.csv"
CHARTS = (
    "strategy_equity.png",
    "classification_metrics.png",
    "confusion_matrices.png",
    "feature_selection_frequency.png",
)
ARTIFACTS = frozenset((*CHARTS, "model_comparison.csv"))
# Starting estimates in seconds, ordered by download, features, training and evaluation.
DEFAULT_ESTIMATES = {"archive": [0, 4, 40, 7], "fresh": [60, 4, 50, 7]}


def read_results(directory: Path, run_id: int, source: str) -> dict:
    """Load the pipeline's own metrics and run settings."""
    with (directory / "model_comparison.csv").open(encoding="utf-8-sig", newline="") as file:
        models = []
        for row in csv.DictReader(file):
            model = row.pop("model")
            models.append({"model": model, **{
                key: value == "True" if key == "ci_excludes_zero" else float(value) if value else None
                for key, value in row.items()
            }})
    if not models:
        raise ValueError("The experiment did not produce any model results.")

    with (directory / "confusion_matrix.csv").open(encoding="utf-8-sig", newline="") as file:
        counts: dict[str, int] = {}
        for row in csv.DictReader(file):
            if row["model"] == models[0]["model"]:
                counts[row["actual"]] = counts.get(row["actual"], 0) + int(row["count"])
    training = json.loads((directory / "training_metadata.json").read_text(encoding="utf-8"))
    evaluation = json.loads((directory / "evaluation_metadata.json").read_text(encoding="utf-8"))
    return {
        "run_id": run_id,
        "source": source,
        "models": models,
        "majority_accuracy": max(counts.values()) / sum(counts.values()),
        "folds": training["n_splits"],
        "start": training["date_start"],
        "end": training["date_end"],
        "horizon": evaluation["horizon"],
        "cost_bps": evaluation["transaction_cost_bps_round_trip"],
    }


class Experiment:
    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.lock = threading.Lock()
        self.logs: deque[str] = deque(maxlen=35)
        self.status = "idle"
        self.stage = -1
        self.source = "archive"
        self.error = ""
        self.run_id = 0
        self.directories = {0: ROOT / "outputs"}
        self.results = None
        self.worker: threading.Thread | None = None
        self.process: subprocess.Popen[str] | None = None
        self.closing = False
        self.estimates = DEFAULT_ESTIMATES.copy()
        self.durations: list[float | None] = [None] * 4
        self.started_at = 0.0
        self.stage_started_at = 0.0
        self.finished_at = 0.0
        try:
            self.results = read_results(self.directories[0], 0, "archive")
        except (OSError, KeyError, ValueError, ZeroDivisionError) as error:
            self.logs.append(f"Saved results are unavailable: {error}")

    def snapshot(self) -> dict:
        with self.lock:
            now = self.finished_at or time.monotonic()
            return {
                "status": self.status,
                "stage": self.stage,
                "source": self.source,
                "error": self.error,
                "logs": list(self.logs) if self.status == "error" else [],
                "results": self.results,
                "estimates": self.estimates.copy(),
                "durations": self.durations.copy(),
                "elapsed": now - self.started_at if self.started_at else 0,
                "stage_elapsed": now - self.stage_started_at if self.stage_started_at else 0,
            }

    def artifact(self, run_id: int, name: str) -> Path | None:
        with self.lock:
            directory = self.directories.get(run_id)
        return directory / name if directory is not None and name in ARTIFACTS else None

    def start(self, source: str) -> bool:
        with self.lock:
            if self.status == "running" or self.closing:
                return False
            self.run_id += 1
            self.status = "running"
            self.stage = 0 if source == "fresh" else 1
            self.source = source
            self.error = ""
            self.durations = [None] * 4
            self.started_at = time.monotonic()
            self.stage_started_at = self.started_at
            self.finished_at = 0.0
            self.logs.clear()
            self.worker = threading.Thread(target=self.run, args=(self.run_id, source), daemon=True)
            self.worker.start()
        return True

    def execute(self, stage: int, script: str, *args: str) -> None:
        env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
        with self.lock:
            if self.closing:
                raise RuntimeError("Dashboard closed.")
            self.stage = stage
            self.stage_started_at = time.monotonic()
            self.logs.append(f"Running {script}")
            process = subprocess.Popen(
                [sys.executable, "-u", "-B", str(ROOT / script), *args],
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            self.process = process
        try:
            with process:
                for line in process.stdout:
                    with self.lock:
                        self.logs.append(line.rstrip())
            if process.returncode:
                raise RuntimeError(f"{script} exited with code {process.returncode}.")
            with self.lock:
                self.durations[stage] = time.monotonic() - self.stage_started_at
        finally:
            with self.lock:
                self.process = None

    def run(self, run_id: int, source: str) -> None:
        try:
            directory = self.workspace / f"run-{run_id}"
            directory.mkdir()
            market = ARCHIVED_PRICES
            if source == "fresh":
                market = directory / "eurusd_daily.csv"
                self.execute(0, "data_pipeline.py", "--start", "2003-01-01", "--output", str(market))
            elif not market.is_file():
                raise RuntimeError("The archived price file is missing. Extract the dataset or choose a fresh download.")
            else:
                with self.lock:
                    self.logs.append("Using the archived EUR/USD dataset.")

            features = directory / "features_h5.csv"
            output = directory / "outputs"
            self.execute(1, "features.py", "--input", str(market), "--horizon", "5", "--output", str(features))
            self.execute(
                2, "train.py", "--data", str(features), "--splits", "5",
                "--initial-train-fraction", "0.60", "--output-dir", str(output),
            )
            self.execute(
                3, "evaluate.py", "--market-data", str(market), "--horizon", "5",
                "--predictions", str(output / "oof_predictions.csv"),
                "--feature-selection", str(output / "feature_selection.csv"),
                "--output-dir", str(output), "--transaction-cost-bps", "0",
            )
            results = read_results(output, run_id, source)
            with self.lock:
                self.directories[run_id] = output
                self.results = results
                self.finished_at = time.monotonic()
                self.estimates[source] = [
                    max(1, duration) if duration is not None else estimate
                    for duration, estimate in zip(self.durations, self.estimates[source], strict=True)
                ]
                self.status = "complete"
                self.logs.append("Experiment complete. Results and charts are ready.")
        except (OSError, RuntimeError, KeyError, ValueError, ZeroDivisionError) as error:
            with self.lock:
                self.finished_at = time.monotonic()
                self.status = "error"
                self.error = str(error)

    def close(self) -> None:
        with self.lock:
            self.closing = True
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
        if self.worker is not None:
            self.worker.join()


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, port: int, experiment: Experiment) -> None:
        self.experiment = experiment
        super().__init__(("127.0.0.1", port), DashboardHandler)
        self.address = f"127.0.0.1:{self.server_port}"


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def log_message(self, format: str, *args: object) -> None:
        # The terminal stays focused on the launch command and shutdown.
        pass

    def send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, data: dict, status: int = 200) -> None:
        self.send_bytes(json.dumps(data, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def send_file(self, path: Path | None) -> None:
        if path is None or not path.is_file():
            self.send_error(404)
            return
        self.send_bytes(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")

    def do_GET(self) -> None:
        if self.headers.get("Host") != self.server.address:
            self.send_error(403)
            return
        path = urlsplit(self.path).path
        experiment = self.server.experiment
        if path == "/":
            self.send_bytes(PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/status":
            self.send_json(experiment.snapshot())
        elif path == "/assets/archivo-black.woff2":
            self.send_file(ROOT / "assets" / "archivo-black.woff2")
        else:
            parts = path.strip("/").split("/")
            if len(parts) == 3 and parts[0] == "files" and parts[1].isascii() and parts[1].isdigit() and len(parts[1]) <= 10:
                self.send_file(experiment.artifact(int(parts[1]), parts[2]))
            else:
                self.send_error(404)

    def do_POST(self) -> None:
        origin = self.headers.get("Origin")
        if self.headers.get("Host") != self.server.address or origin not in (None, f"http://{self.server.address}"):
            self.send_error(403)
            return
        if urlsplit(self.path).path != "/api/run":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json({"error": "Send the data source as JSON."}, 415)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 256:
                raise ValueError
            data = json.loads(self.rfile.read(length))
            source = data["source"]
            if source not in ("archive", "fresh"):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            self.send_json({"error": "Choose archived prices or a fresh download."}, 400)
            return
        if not self.server.experiment.start(source):
            self.send_json({"error": "An experiment is already running."}, 409)
            return
        self.send_json(self.server.experiment.snapshot(), 202)


PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EUR/USD Direction Prediction</title>
<style>
@font-face{font-family:"Archivo Black";src:url("/assets/archivo-black.woff2") format("woff2");font-style:normal;font-weight:400;font-display:swap}
:root{color-scheme:light;--page:#f5f4ed;--surface:#fffef8;--ink:#171b13;--muted:#52594a;--line:#d9ddcb;--lime:#d0f05c;--wash:#eff4db;--danger:#952f28;--head:"Archivo Black","Arial Black",sans-serif}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,sans-serif}
main{width:min(1312px,calc(100% - 60px));margin:0 auto 44px}
h1,h2,p,figure{margin:0}
h1,h2{font:400 24px/1.1 var(--head);letter-spacing:-.045em}
h1{font-size:clamp(34px,5.1vw,65px)}
header{padding:29px 0 19px} header p{margin-top:8px;color:var(--muted)}
a{color:inherit;text-underline-offset:4px}
button,select{font:inherit;cursor:pointer}
button:disabled,select:disabled{cursor:wait;opacity:.65}
button:focus-visible,select:focus-visible,a:focus-visible,summary:focus-visible,.table-scroll:focus-visible{outline:3px solid #597600;outline-offset:3px}
.panel,.run-panel,.empty{background:var(--surface);border:1px solid var(--line);border-radius:16px}
.run-panel{padding:16px 18px 14px}
form,.progress-meta,.result-head,.chart-tab-bar,.comparison-head{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
form label{font-weight:700;font-size:13px}
select,.primary{min-height:37px;border-radius:7px;padding:6px 9px;font-size:14px}
select{max-width:100%;background:#fff;color:var(--ink);border:1px solid #bfc6b2}
.primary{background:var(--lime);color:var(--ink);border:1px solid #b5d947;font-weight:750;padding-inline:14px}
.primary:hover:enabled{background:#def779}
.progress-meta{justify-content:space-between;margin-top:10px}
.status,.timing{font-size:13px}
.status{font-weight:700}
.status.error,.negative{color:var(--danger)}
.timing,.meta,.note{color:var(--muted)}
.timing,td,.stage-time{font-variant-numeric:tabular-nums}
progress{appearance:none;display:block;width:100%;height:8px;margin:5px 0 0;border:0;border-radius:9px;background:#e7e9dc;overflow:hidden}
progress::-webkit-progress-bar{background:#e7e9dc;border-radius:9px}
progress::-webkit-progress-value{background:#95b925;border-radius:9px;transition:width .35s ease}
progress::-moz-progress-bar{background:#95b925;border-radius:9px}
.steps{display:grid;grid-auto-columns:minmax(0,1fr);grid-auto-flow:column;gap:12px;margin:9px 0 0;padding:0;list-style:none}
.steps li{display:flex;align-items:center;flex-wrap:wrap;gap:2px 8px;color:var(--muted);font-size:12px}
.step-title{font-weight:700}
.steps li[data-state=current] .step-title{color:var(--ink);background:var(--wash);border-radius:4px;padding:0 4px}
.steps li[data-state=done] .stage-time{color:#496010}
.error-log{margin-top:9px;font-size:13px}
pre{max-height:200px;overflow:auto;white-space:pre-wrap;margin:6px 0 0;padding:8px;background:var(--wash);font:12px/1.4 Consolas,monospace}
.result-head{justify-content:space-between;align-items:baseline;margin:19px 0 9px}
.meta,.note{font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:0 0 11px}
.kpi{min-width:0;padding:11px 14px 12px;background:var(--surface);border:1px solid var(--line);border-radius:13px}
.kpi:first-child{background:var(--lime);border-color:#b5d947}
.kpi dt{font-size:12px;font-weight:750}
.kpi dd{margin:0}
.kpi .kpi-value{font:400 clamp(24px,3vw,42px)/1.16 var(--head);letter-spacing:-.048em;margin:3px 0 2px;font-variant-numeric:tabular-nums}
.kpi .kpi-detail{font-size:12px;color:var(--muted)}
.kpi:first-child .kpi-detail{color:#384418}
.results-grid{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);gap:12px;align-items:start}
.panel,.empty{padding:15px;min-width:0}
.panel h2{font-size:19px}
.chart-tab-bar{margin:9px 0;gap:5px}
.chart-tab-bar button{background:#fff;color:var(--ink);border:1px solid var(--line);border-radius:7px;padding:5px 8px;font-size:12px;font-weight:650}
.chart-tab-bar button:hover{background:var(--wash)}
.chart-tab-bar button[aria-pressed=true]{background:var(--lime);border-color:#bddd51}
figure a{display:block;background:white;border:1px solid var(--line);border-radius:9px;padding:4px}
img{display:block;width:100%;aspect-ratio:2.05 / 1;object-fit:contain;max-height:360px}
.comparison-head{justify-content:space-between}
.download{font-size:12px;font-weight:700}
.table-scroll{overflow:auto;margin-top:7px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:8px 5px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child{text-align:left}
thead th{color:var(--muted);font-size:11px}
tr.best{background:var(--wash)}
.note{margin-top:8px}
.empty{margin-top:12px}
[hidden]{display:none!important}
@media(max-width:900px){.results-grid{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:560px){main{width:calc(100% - 24px)}header{padding:20px 0 13px}.run-panel,.panel{padding:12px}form,.progress-meta,.steps{gap:6px}.steps li{font-size:11px}.table-scroll table{font-size:12px}th,td{padding-inline:4px}}
@media(prefers-reduced-motion:reduce){progress::-webkit-progress-value{transition:none}}
</style>
</head>
<body>
<main>
<header>
  <h1>EUR/USD direction prediction</h1>
  <p>Five daily candles ahead · Three classifiers</p>
</header>

<section class="run-panel" aria-label="Run an experiment">
  <form id="controls">
    <label for="source">Price source</label>
    <select id="source">
      <option value="archive">Archived report data</option>
      <option value="fresh">Fresh Yahoo Finance download</option>
    </select>
    <button class="primary" id="run" type="submit" disabled>Run experiment</button>
  </form>
  <div class="progress-meta">
    <p id="status" class="status" role="status">Loading…</p>
    <p id="timing" class="timing"></p>
  </div>
  <progress id="progress" max="100" value="0" aria-label="Estimated experiment progress"></progress>
  <ol id="steps" class="steps" aria-label="Pipeline stages">
    <li hidden><span class="step-title">Download prices</span><span class="stage-time"></span></li>
    <li><span class="step-title">Build features</span><span class="stage-time"></span></li>
    <li><span class="step-title">Train models</span><span class="stage-time"></span></li>
    <li><span class="step-title">Evaluate</span><span class="stage-time"></span></li>
  </ol>
  <details class="error-log" id="log-area" hidden><summary>Error details</summary><pre id="logs"></pre></details>
</section>

<section id="results" aria-labelledby="result-title" hidden>
  <div class="result-head"><h2 id="result-title">Results</h2><p class="meta" id="data-range"></p></div>
  <dl class="kpis" aria-label="Experiment highlights">
    <div class="kpi"><dt>Best accuracy</dt><dd class="kpi-value" id="kpi-accuracy"></dd><dd class="kpi-detail" id="kpi-accuracy-detail"></dd></div>
    <div class="kpi"><dt>ROC AUC</dt><dd class="kpi-value" id="kpi-auc"></dd><dd class="kpi-detail" id="kpi-auc-detail"></dd></div>
    <div class="kpi"><dt>Backtest return</dt><dd class="kpi-value" id="kpi-return"></dd><dd class="kpi-detail" id="kpi-return-detail"></dd></div>
    <div class="kpi"><dt>Trades per model</dt><dd class="kpi-value" id="kpi-trades"></dd><dd class="kpi-detail" id="kpi-trades-detail"></dd></div>
  </dl>
  <div class="results-grid">
    <section class="panel" aria-labelledby="chart-title">
      <h2 id="chart-title">Experiment charts</h2>
      <div id="tabs" class="chart-tab-bar" role="group" aria-label="Select chart">
        <button type="button" data-chart="strategy_equity.png">Strategy equity</button>
        <button type="button" data-chart="classification_metrics.png">Classification</button>
        <button type="button" data-chart="confusion_matrices.png">Confusion matrices</button>
        <button type="button" data-chart="feature_selection_frequency.png">Feature selection</button>
      </div>
      <figure><a id="chart-link" target="_blank" rel="noopener" aria-label="Open chart full size"><img id="chart" alt=""></a></figure>
    </section>
    <section class="panel" aria-labelledby="model-title">
      <div class="comparison-head">
        <h2 id="model-title">Model comparison</h2>
        <a id="download" class="download" download="model_comparison.csv">Download CSV</a>
      </div>
      <div class="table-scroll" tabindex="0" aria-label="Model comparison table">
        <table>
          <thead><tr><th scope="col">Model</th><th scope="col">Accuracy</th><th scope="col">F1</th><th scope="col">ROC AUC</th><th scope="col">Return</th></tr></thead>
          <tbody id="models"></tbody>
        </table>
      </div>
      <p class="note" id="comparison-note"></p>
      <p class="note" id="benchmark"></p>
    </section>
  </div>
</section>
<p class="empty" id="empty" hidden>Run the experiment to generate results.</p>
</main>
<script>
const get = id => document.getElementById(id);
const stageNames = ["Download prices", "Build features", "Train models", "Evaluate"];
const chartText = {
  "strategy_equity.png": "Equity curves and matched long benchmark.",
  "classification_metrics.png": "Held-out classification scores by model.",
  "confusion_matrices.png": "Actual and predicted direction counts by model.",
  "feature_selection_frequency.png": "Indicator selection frequency across folds."
};
const pct = n => n == null ? "—" : (100 * n).toFixed(2) + "%";
const signedPct = n => n == null ? "—" : (n > 0 ? "+" : "") + pct(n);
const decimal = n => n == null ? "—" : n.toFixed(3);
const asset = (result, file) => "/files/" + result.run_id + "/" + file;
let displayed = null;
let chart = "strategy_equity.png";
let pending = false;
let latest;

function label(id, content) {
  const element = get(id);
  if (element.textContent !== content) element.textContent = content;
}

function duration(seconds, round = Math.round) {
  const total = round(seconds);
  if (total >= 60) return Math.floor(total / 60) + "m " + (total % 60) + "s";
  return total + "s";
}

function showProgress(state) {
  const running = state.status === "running";
  const chosen = get("source").value;
  const showingRun = running || (state.status !== "idle" && state.source === chosen);
  const complete = showingRun && state.status === "complete";
  const failed = showingRun && state.status === "error";
  const source = showingRun ? state.source : chosen;
  const estimates = state.estimates[source];
  const expected = estimates.reduce((sum, value) => sum + value, 0);
  const completed = showingRun ? state.durations : [null, null, null, null];
  const spentWeight = estimates.reduce((sum, value, i) => sum + (completed[i] !== null ? value : 0), 0);
  const activeWeight = running && completed[state.stage] === null
    ? Math.min(state.stage_elapsed, estimates[state.stage] * 0.95) : 0;
  const progress = complete ? 100 : showingRun ? Math.min(99, 100 * (spentWeight + activeWeight) / expected) : 0;
  get("progress").value = progress;

  let timing = "Estimated total: " + duration(expected, Math.ceil);
  if (complete) timing = "Finished in " + duration(state.elapsed);
  if (failed) timing = "Stopped after " + duration(state.elapsed);
  if (running) {
    const later = estimates.slice(state.stage + 1).reduce((sum, value) => sum + value, 0);
    const active = estimates[state.stage] - state.stage_elapsed;
    const remaining = later + (completed[state.stage] === null ? Math.max(0, active) : 0);
    timing = completed[state.stage] === null && active <= 0
      ? "Taking longer than estimated · " + duration(state.elapsed) + " elapsed"
      : "About " + duration(Math.max(1, remaining), Math.ceil) + " left · " + duration(state.elapsed) + " elapsed";
  }
  label("timing", timing);
  for (const [i, step] of [...get("steps").children].entries()) {
    step.hidden = i === 0 && source === "archive";
    const isActive = running && i === state.stage && completed[i] === null;
    step.dataset.state = completed[i] !== null ? "done" : isActive ? "current" : "";
    if (isActive) step.setAttribute("aria-current", "step");
    else step.removeAttribute("aria-current");
    step.querySelector(".stage-time").textContent = completed[i] !== null
      ? duration(completed[i])
      : isActive ? duration(state.stage_elapsed) + " / ~" + duration(estimates[i], Math.ceil)
      : "~" + duration(estimates[i], Math.ceil);
  }
}

function selectChart() {
  if (!displayed) return;
  const src = asset(displayed, chart);
  get("chart-link").href = src;
  get("chart").src = src;
  get("chart").alt = chartText[chart];
  for (const button of get("tabs").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.chart === chart));
  }
}

function render(result) {
  if (!result || (displayed && displayed.run_id === result.run_id)) return;
  displayed = result;
  const leader = result.models.reduce((best, model) => model.accuracy > best.accuracy ? model : best);
  label("kpi-accuracy", pct(leader.accuracy));
  label("kpi-accuracy-detail", leader.model + " · " + pct(result.majority_accuracy) + " majority class");
  label("kpi-auc", decimal(leader.roc_auc));
  label("kpi-auc-detail", leader.model + " · F1 " + decimal(leader.f1_up));
  label("kpi-return", signedPct(leader.strategy_cumulative_return));
  get("kpi-return").classList.toggle("negative", leader.strategy_cumulative_return < 0);
  label("kpi-return-detail", leader.model + " · Matched long " + signedPct(leader.buy_hold_cumulative_return));
  label("kpi-trades", leader.strategy_n_trades.toLocaleString("en-US"));
  label("kpi-trades-detail", leader.n_predictions.toLocaleString("en-US") + " held-out predictions");
  get("models").replaceChildren(...result.models.map(model => {
    const row = document.createElement("tr");
    if (model.accuracy === leader.accuracy) row.className = "best";
    const values = [model.model, pct(model.accuracy), decimal(model.f1_up), decimal(model.roc_auc), signedPct(model.strategy_cumulative_return)];
    values.forEach((value, index) => {
      const cell = document.createElement(index === 0 ? "th" : "td");
      if (index === 0) cell.scope = "row";
      if (index === 4 && model.strategy_cumulative_return < 0) cell.className = "negative";
      cell.textContent = value;
      row.append(cell);
    });
    return row;
  }));
  const sample = result.models[0];
  label("result-title", result.run_id === 0 ? "Saved report results" : "Latest experiment results");
  label("data-range", (result.source === "fresh" ? "Fresh Yahoo Finance data" : "Archived report data") + " · " + result.start + " to " + result.end);
  label("comparison-note", result.folds + " test folds · " + sample.n_predictions.toLocaleString("en-US") + " predictions and " + sample.strategy_n_trades.toLocaleString("en-US") + " trades per model");
  label("benchmark", "Majority class " + pct(result.majority_accuracy) + " · Matched long " + signedPct(sample.buy_hold_cumulative_return) + " · " + result.cost_bps + " bps round-trip cost");
  get("download").href = asset(result, "model_comparison.csv");
  selectChart();
  get("results").hidden = false;
}

function update(state) {
  latest = state;
  const running = state.status === "running";
  if (running) get("source").value = state.source;
  const messages = {
    idle: "Ready to run",
    running: stageNames[state.stage],
    complete: "Run complete",
    error: state.error
  };
  get("status").classList.toggle("error", state.status === "error");
  label("status", messages[state.status]);
  get("run").disabled = running || pending;
  get("source").disabled = running || pending;
  label("run", running ? "Running…" : "Run experiment");
  get("empty").hidden = Boolean(state.results);
  get("log-area").hidden = state.status !== "error" || !state.logs.length;
  if (state.status === "error") label("logs", state.logs.join("\\n"));
  showProgress(state);
  render(state.results);
}

async function poll() {
  try {
    const response = await fetch("/api/status", {cache: "no-store"});
    if (!response.ok) throw new Error();
    const state = await response.json();
    if (!pending) update(state);
  } catch {
    label("status", "Dashboard disconnected. Check PowerShell.");
    get("run").disabled = true;
  } finally {
    setTimeout(poll, 850);
  }
}

get("source").addEventListener("change", () => {
  if (latest) showProgress(latest);
});
get("tabs").addEventListener("click", event => {
  if (!event.target.dataset.chart) return;
  chart = event.target.dataset.chart;
  selectChart();
});
get("controls").addEventListener("submit", async event => {
  event.preventDefault();
  if (pending || get("run").disabled) return;
  pending = true;
  get("run").disabled = true;
  get("source").disabled = true;
  try {
    const response = await fetch("/api/run", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({source: get("source").value})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    pending = false;
    update(data);
  } catch (error) {
    label("status", error.message || "Could not start the experiment.");
    get("run").disabled = false;
    get("source").disabled = false;
  } finally {
    pending = false;
  }
});
poll();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0, help="Local port. Default: any available port.")
    parser.add_argument("--no-browser", action="store_true", help="Print the address without opening a browser.")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535.")

    with tempfile.TemporaryDirectory(prefix="eurusd-dashboard-") as directory:
        experiment = Experiment(Path(directory))
        try:
            with DashboardServer(args.port, experiment) as server:
                url = f"http://{server.address}/"
                print(f"EUR/USD dashboard: {url}", flush=True)
                print("Press Ctrl+C here to close the dashboard.", flush=True)
                if not args.no_browser:
                    webbrowser.open(url)
                server.serve_forever()
        except KeyboardInterrupt:
            pass
        except OSError as error:
            parser.exit(1, f"Could not start the dashboard: {error}\n")
        finally:
            experiment.close()


if __name__ == "__main__":
    main()

