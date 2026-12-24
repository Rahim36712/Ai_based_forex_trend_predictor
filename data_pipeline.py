"""Download and clean daily EUR/USD OHLCV data from Yahoo Finance."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import pandas as pd
import yfinance as yf


TICKER = "EURUSD=X"
EXCHANGE_TIMEZONE = "Europe/London"
REQUIRED_COLUMNS = ["Open", "High", "Low", "Close"]


def _flatten_yfinance_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ordinary price columns for both flat and MultiIndex yfinance output."""
    if not isinstance(frame.columns, pd.MultiIndex):
        return frame

    for level in range(frame.columns.nlevels):
        values = frame.columns.get_level_values(level)
        if TICKER in values:
            frame = frame.xs(TICKER, axis=1, level=level)
            break

    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [next((str(part) for part in col if str(part) in {
            "Open", "High", "Low", "Close", "Adj Close", "Volume"
        }), str(col[-1])) for col in frame.columns]
    return frame


def clean_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize Yahoo data and remove rows with unusable OHLC prices."""
    frame = _flatten_yfinance_columns(frame.copy())
    frame.columns = [str(column).strip().title() for column in frame.columns]

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Downloaded data is missing required columns: {missing}")

    if "Volume" not in frame.columns:
        # Yahoo often reports no meaningful volume for spot FX.
        frame["Volume"] = float("nan")

    frame.index = pd.to_datetime(frame.index, errors="coerce")
    frame = frame.loc[~frame.index.isna()].copy()
    if frame.index.tz is not None:
        frame.index = frame.index.tz_localize(None)
    frame.index.name = "Date"

    for column in REQUIRED_COLUMNS + ["Volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame[REQUIRED_COLUMNS + ["Volume"]]
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.dropna(subset=REQUIRED_COLUMNS)
    frame = frame[(frame[REQUIRED_COLUMNS] > 0).all(axis=1)]
    frame = frame[frame["High"] >= frame["Low"]]
    frame = frame[(frame["High"] >= frame[["Open", "Close"]].max(axis=1))]
    frame = frame[(frame["Low"] <= frame[["Open", "Close"]].min(axis=1))]

    if frame.empty:
        raise ValueError("No valid OHLC rows remain after cleaning.")
    return frame


def _download_yahoo_chart(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fetch the same Yahoo daily fields if yfinance cannot reach its host."""
    params = urlencode({
        "period1": int(start.tz_localize(EXCHANGE_TIMEZONE).timestamp()),
        "period2": int(end.tz_localize(EXCHANGE_TIMEZONE).timestamp()),
        "interval": "1d",
    })
    ticker = quote(TICKER, safe="")
    request = Request(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?{params}",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urlopen(request, timeout=10) as response:
        chart = json.load(response)["chart"]["result"][0]
    dates = pd.to_datetime(chart["timestamp"], unit="s", utc=True)
    dates = dates.tz_convert(chart["meta"]["exchangeTimezoneName"]).normalize()
    return pd.DataFrame(chart["indicators"]["quote"][0], index=dates)


def download_daily_data(start: str, end: str | None = None) -> pd.DataFrame:
    """Fetch daily EUR/USD bars strictly before the current UTC date."""
    today_utc = pd.Timestamp(datetime.now(timezone.utc).date())
    start_date = pd.Timestamp(start)
    end_date = min(pd.Timestamp(end), today_utc) if end is not None else today_utc
    if end_date <= start_date:
        raise ValueError("The exclusive end date must be later than the start date.")
    raw = yf.download(
        TICKER,
        start=start,
        end=end_date.date().isoformat(),
        interval="1d",
        auto_adjust=False,
        actions=False,
        progress=False,
        multi_level_index=False,
        threads=False,
        timeout=8,
    )
    download_method = "yfinance"
    if raw is None or raw.empty:
        print("Trying the alternate Yahoo Finance endpoint.")
        try:
            raw = _download_yahoo_chart(start_date, end_date)
        except (URLError, TimeoutError, ValueError, KeyError, TypeError, IndexError) as error:
            raise RuntimeError(
                f"Yahoo Finance returned no data for {TICKER}. Check the date range or try again later."
            ) from error
        download_method = "Yahoo chart endpoint"
    # Apply the cutoff locally as well in case the provider includes the boundary.
    prices = clean_ohlcv(raw)
    prices = prices.loc[(prices.index >= start_date) & (prices.index < end_date)]
    if prices.empty:
        raise ValueError("No daily bars precede the exclusive end date.")
    prices.attrs["effective_end_exclusive"] = end_date.date().isoformat()
    prices.attrs["download_method"] = download_method
    return prices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2003-01-01", help="Inclusive start date (YYYY-MM-DD).")
    parser.add_argument("--end", default=None, help="Exclusive end date (YYYY-MM-DD), capped at the current UTC date.")
    parser.add_argument("--output", default="data/raw/eurusd_daily.csv", help="Output CSV path.")
    args = parser.parse_args()

    start_date = pd.Timestamp(args.start)
    end_date = pd.Timestamp(args.end) if args.end else None
    if end_date is not None and end_date <= start_date:
        parser.error("--end must be later than --start (Yahoo Finance treats --end as exclusive).")

    try:
        prices = download_daily_data(args.start, args.end)
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(output, index_label="Date", date_format="%Y-%m-%d")
    sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
    metadata = {
        "source": "Yahoo Finance",
        "ticker": TICKER,
        "interval": "1d",
        "download_method": prices.attrs["download_method"],
        "requested_start_inclusive": start_date.date().isoformat(),
        "requested_end_exclusive": end_date.date().isoformat() if end_date is not None else None,
        "effective_end_exclusive": prices.attrs["effective_end_exclusive"],
        "actual_start": prices.index.min().date().isoformat(),
        "actual_end": prices.index.max().date().isoformat(),
        "rows": int(len(prices)),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "csv_sha256": sha256,
        "python_version": platform.python_version(),
        "yfinance_version": version("yfinance"),
    }
    metadata_path = output.with_name(f"{output.stem}.metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(prices):,} daily rows to {output}")
    print(f"Date range: {prices.index.min().date()} through {prices.index.max().date()}")
    print(f"Saved download provenance to {metadata_path}")
    if prices["Volume"].notna().sum() == 0 or (prices["Volume"].fillna(0) == 0).all():
        print("Note: Yahoo Finance provides no usable spot-FX volume here; volume is retained but not used as a feature.")


if __name__ == "__main__":
    main()
