"""Fetch the post-cutoff "new batch" (2026-07-01 -> today) in the same schema as the history.

Sources
- Prices (default, PRICE_SOURCE=official): only the official PSX Market Summary file of each session
          (dps.psx.com.pk). Days are appended to the saved batch; any missing session (server down,
          late file) is back-filled from PSX's archive on the next run, holidays simply have no file.
          A stock missing from a file is skipped for that day instead of stopping the run.
          Rebuilt from the official files, Jul 1 - Dec 3 2026 matched the psxdata batch exactly.
- Prices (PRICE_SOURCE=psxdata, kept but not used daily): psxdata REST API, the source of the
          2017-2026 history; recent sessions are overridden by the official file.
- Corporate actions: PSX's own "previous close" is adjusted on ex-dates. A mismatch with our saved
          close is logged to new_batch/corporate_actions.csv: a round-rupee drop is a cash dividend
          (left unadjusted, like the history), anything else is a bonus/split and is back-adjusted
          when features are built (src.monitoring.batch).
- Macro:  Brent / USD-PKR / dollar index from Yahoo Finance or FRED. For each series every candidate
          source is compared with the values already in `stocks_with_macro.csv` over the overlap
          window (June 2026); the source that reproduces the history is used, so the new batch is
          on the same scale (e.g. the history's `dxy_close` is FRED's broad dollar index, ~118, not DXY).

Output: `psx_historical_data/new_batch/stocks_with_macro_new.csv` with the exact columns of
`stocks_with_macro.csv`, only rows dated after the historical cutoff.

Usage: python -m src.data.fetch_new_batch [--end YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
from io import StringIO
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

from src.data.psx_files import download_file, parse_market_summary
from src.nlp.entity_mapper import KSE30_SYMBOLS

HISTORY_PATH = Path("psx_historical_data/stocks_with_macro.csv")
NEW_BATCH_DIR = Path("psx_historical_data/new_batch")
NEW_BATCH_PATH = NEW_BATCH_DIR / "stocks_with_macro_new.csv"
REPORT_PATH = Path("reports/new_batch_fetch.json")

PSXDATA_API_URL = os.environ.get("PSXDATA_API_URL", "https://psxdata-api.fastapicloud.dev")
HTTP_HEADERS = {"User-Agent": "psx-sentient/1.0 (+https://github.com/JunaidMu/PSX-Sentient)"}
OVERLAP_START = "2026-06-01"

MACRO_CANDIDATES: dict[str, list[tuple[str, str]]] = {
    "brent_close": [("yahoo", "BZ=F"), ("fred", "DCOILBRENTEU"), ("yahoo", "BNO")],
    "usdpkr_close": [("yahoo", "PKR=X")],
    "dxy_close": [("fred", "DTWEXBGS"), ("yahoo", "DX-Y.NYB"), ("yahoo", "DX=F")],
}
MAX_OVERLAP_MISMATCH = 0.01  # mean absolute relative difference allowed vs. history
MIN_SYMBOLS_PER_SESSION = 27  # a complete PSX session has data for (almost) all 30 symbols
MIN_VOLUME_RATIO = 0.2  # median volume below 20% of the trailing norm = partial/intraday snapshot
RECENT_OFFICIAL_DAYS = 7  # recent business days always taken from the official PSX closing file
DAILY_DIR = Path("psx_historical_data/daily")

PRICE_SOURCE = os.environ.get("PRICE_SOURCE", "official")  # "official" (PSX files only) or "psxdata"
CORPORATE_ACTIONS_PATH = NEW_BATCH_DIR / "corporate_actions.csv"
PREV_CLOSE_TOLERANCE = 0.002  # PSX prev close within 0.2% of our close = no corporate action
SPLIT_RATIO_LIMIT = 0.75  # a >25% overnight adjustment is never a cash dividend


RAW_CACHE_DIR = NEW_BATCH_DIR / "raw"


def fetch_symbol_prices(symbol: str, start: str, end: str, session: requests.Session) -> pd.DataFrame:
    """Fetch one symbol, retrying rate limits, 5xx errors and timeouts; cache the raw JSON per run."""
    cache = RAW_CACHE_DIR / f"{symbol}_{start}_{end}.json"
    if cache.exists():
        rows = json.loads(cache.read_text(encoding="utf-8"))
    else:
        url = f"{PSXDATA_API_URL}/stocks/{symbol}/historical"
        rows = None
        for attempt in range(6):
            try:
                resp = session.get(url, params={"start": start, "end": end}, headers=HTTP_HEADERS, timeout=90)
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
                continue
            if resp.status_code == 429 or resp.status_code >= 500:  # rate limit or transient upstream error
                time.sleep(int(resp.headers.get("Retry-After", 5)) * (attempt + 1))
                continue
            resp.raise_for_status()
            rows = resp.json().get("data", [])
            break
        if rows is None:
            raise RuntimeError(f"psxdata API failed repeatedly for {symbol}")
        RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rows), encoding="utf-8")
        time.sleep(1.1)  # stay under the API's 60 requests/minute limit
    df = pd.DataFrame(rows)
    df["symbol"] = symbol
    return df


def fetch_all_prices(start: str, end: str) -> pd.DataFrame:
    session = requests.Session()
    frames = []
    for sym in KSE30_SYMBOLS:
        frames.append(fetch_symbol_prices(sym, start, end, session))
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df[["symbol", "date", "open", "high", "low", "close", "volume", "is_anomaly"]]


def _fetch_macro_series(kind: str, ticker: str, start: str, end: str) -> pd.Series:
    if kind == "fred":
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={ticker}"
        raw = pd.read_csv(StringIO(requests.get(url, headers=HTTP_HEADERS, timeout=60).text))
        raw.columns = ["date", "value"]
        s = pd.Series(pd.to_numeric(raw["value"], errors="coerce").to_numpy(), index=pd.to_datetime(raw["date"]))
    else:
        import yfinance as yf

        # Ticker.history is more reliable than yf.download on throttled networks
        end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        data = yf.Ticker(ticker).history(start=start, end=end_excl, auto_adjust=False, timeout=60)
        s = data["Close"]
        s.index = pd.to_datetime(s.index.date)
    s = s.dropna()
    return s[(s.index >= start) & (s.index <= end)].astype("float64")


def choose_macro_sources(history: pd.DataFrame, end: str, strict: bool = True) -> tuple[dict[str, pd.Series], dict[str, dict]]:
    """For each macro column pick the candidate source that reproduces the history on the overlap.

    strict=False skips a column with no working source instead of raising (the caller carries the
    last known value forward)."""
    hist_cal = history.drop_duplicates("date").set_index("date").sort_index()
    overlap = hist_cal.loc[OVERLAP_START:]
    chosen: dict[str, pd.Series] = {}
    report: dict[str, dict] = {}
    for col, candidates in MACRO_CANDIDATES.items():
        tried = {}
        for kind, ticker in candidates:
            try:
                s = _fetch_macro_series(kind, ticker, "2026-05-01", end)
            except Exception as exc:
                tried[f"{kind}:{ticker}"] = f"error: {str(exc)[:80]}"
                continue
            aligned = s.reindex(pd.date_range("2026-05-01", end, freq="D")).ffill().reindex(overlap.index)
            mismatch = float((aligned / overlap[col] - 1.0).abs().mean())
            tried[f"{kind}:{ticker}"] = round(mismatch, 5)
            if np.isfinite(mismatch) and mismatch <= MAX_OVERLAP_MISMATCH and col not in chosen:
                chosen[col] = s
                report[col] = {"source": f"{kind}:{ticker}", "overlap_mismatch": round(mismatch, 5)}
        report.setdefault(col, {"source": None})
        report[col]["candidates"] = tried
        if col not in chosen and strict:
            raise RuntimeError(f"No macro source matches the history for {col}: {tried}")
    return chosen, report


def build_new_batch(end: str | None = None, source: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Daily entry point: official PSX files by default; PRICE_SOURCE=psxdata switches back."""
    if (source or PRICE_SOURCE) == "psxdata":
        return build_new_batch_psxdata(end)
    return build_new_batch_official(end)


# ----------------------------------------------------------------------------- official PSX files only
def classify_adjustment(our_prev: float, psx_prev: float) -> str | None:
    """What PSX's adjusted previous close says happened overnight.

    None             - no adjustment (within 0.2%)
    "dividend"       - a round-rupee drop (multiple of Rs 0.05): cash dividend, left unadjusted
    "split_or_bonus" - a ratio adjustment (bonus shares, split, rights): back-adjust history
    """
    if not (np.isfinite(our_prev) and np.isfinite(psx_prev)) or our_prev <= 0 or psx_prev <= 0:
        return None
    ratio = psx_prev / our_prev
    if abs(ratio - 1.0) <= PREV_CLOSE_TOLERANCE:
        return None
    cents = round((our_prev - psx_prev) * 100, 4)
    if ratio >= SPLIT_RATIO_LIMIT and ratio < 1.0 and abs(cents - round(cents)) < 1e-6 and round(cents) % 5 == 0:
        return "dividend"
    return "split_or_bonus"


def _official_session(day: str) -> pd.DataFrame | None:
    """The 30 stocks from one session's official Market Summary (None = holiday / not published yet)."""
    path = download_file(day, "market_summary", DAILY_DIR / day)
    if path is None:
        return None
    try:
        ms = parse_market_summary(path)
    except Exception:
        return None
    return ms[ms["symbol"].isin(KSE30_SYMBOLS)].copy()


def detect_corporate_actions(sessions: pd.DataFrame, raw_closes: pd.DataFrame) -> pd.DataFrame:
    """Compare each session's PSX previous close with our saved previous close per stock."""
    cols = ["symbol", "ex_date", "kind", "our_prev_close", "psx_prev_close", "ratio", "amount"]
    if sessions.empty:
        return pd.DataFrame(columns=cols)
    closes = (raw_closes.assign(date=pd.to_datetime(raw_closes["date"]))
              .drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"]))
    closes["our_prev"] = closes.groupby("symbol")["close"].shift(1)
    s = sessions.assign(date=pd.to_datetime(sessions["date"])).merge(
        closes[["symbol", "date", "our_prev"]], on=["symbol", "date"], how="left")
    s["kind"] = [classify_adjustment(a, b) for a, b in zip(s["our_prev"].astype(float), s["prev_close"].astype(float))]
    s = s[s["kind"].notna()]
    return pd.DataFrame({
        "symbol": s["symbol"], "ex_date": s["date"].dt.strftime("%Y-%m-%d"), "kind": s["kind"],
        "our_prev_close": s["our_prev"], "psx_prev_close": s["prev_close"],
        "ratio": (s["prev_close"] / s["our_prev"]).round(6), "amount": (s["our_prev"] - s["prev_close"]).round(2),
    }, columns=cols).reset_index(drop=True)


def build_new_batch_official(end: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Append every missing session from the official PSX files; never calls the psxdata API."""
    end = end or pd.Timestamp.now(tz="Asia/Karachi").strftime("%Y-%m-%d")
    history = pd.read_csv(HISTORY_PATH, parse_dates=["date"])
    cutoff = history["date"].max()
    if NEW_BATCH_PATH.exists():
        base = pd.read_csv(NEW_BATCH_PATH, parse_dates=["date"])
    else:
        base = pd.DataFrame(columns=history.columns)
        base["date"] = pd.to_datetime(base["date"])
    base_raw = base[["symbol", "date", "open", "high", "low", "close", "volume", "is_anomaly"]]

    # 1. every business day after the cutoff that we don't have yet (missed days back-fill themselves)
    have = set(pd.to_datetime(base["date"]))
    wanted = [d for d in pd.bdate_range(cutoff + pd.Timedelta(days=1), end) if d not in have]
    sessions, no_file, missing_symbols = [], [], {}
    for d in wanted:
        day = d.strftime("%Y-%m-%d")
        ms = _official_session(day)
        if ms is None or ms.empty:
            no_file.append(day)  # holiday, or today's file not published yet
            continue
        absent = sorted(set(KSE30_SYMBOLS) - set(ms["symbol"]))
        if absent:
            missing_symbols[day] = absent  # suspended / not traded: skip those stocks, keep the rest
        sessions.append(ms)
    added = pd.concat(sessions, ignore_index=True) if sessions else pd.DataFrame(
        columns=["symbol", "date", "open", "high", "low", "close", "volume", "prev_close"])

    # 2. corporate actions, from PSX's adjusted previous close (new sessions + any cached files)
    hist_tail = history[history["date"] == cutoff][["symbol", "date", "original_close"]].rename(columns={"original_close": "close"})
    raw_closes = pd.concat([hist_tail, base_raw[["symbol", "date", "close"]], added[["symbol", "date", "close"]]], ignore_index=True)
    cached = [d for d in sorted(have) if (DAILY_DIR / d.strftime("%Y-%m-%d") / "market_summary.Z").exists()]
    rescanned = [s for s in (_official_session(d.strftime("%Y-%m-%d")) for d in cached) if s is not None]
    scan = pd.concat([added, *rescanned], ignore_index=True) if rescanned else added
    events = detect_corporate_actions(scan, raw_closes)
    old_events = pd.read_csv(CORPORATE_ACTIONS_PATH) if CORPORATE_ACTIONS_PATH.exists() else events.iloc[0:0]
    all_events = (pd.concat([old_events, events], ignore_index=True)
                  .drop_duplicates(["symbol", "ex_date"], keep="last").sort_values(["ex_date", "symbol"]))
    new_events = events[~events.set_index(["symbol", "ex_date"]).index.isin(old_events.set_index(["symbol", "ex_date"]).index)]

    # 3. same raw schema as stocks_with_macro.csv (exactly what the psxdata path produced)
    new = pd.concat([base_raw, added.drop(columns=["prev_close"], errors="ignore").assign(is_anomaly=False)
                     [["symbol", "date", "open", "high", "low", "close", "volume", "is_anomaly"]]], ignore_index=True)
    new["date"] = pd.to_datetime(new["date"])
    for col in ("open", "high", "low", "close", "volume"):
        new[col] = pd.to_numeric(new[col])
        new[f"original_{col}"] = new[col]
    new["adjustment_factor"] = 1.0  # bonus/split back-adjustment is applied at feature time (batch.py)
    tail = history[history["date"] == cutoff][["symbol", "close"]].rename(columns={"close": "prev_hist_close"})
    new = new.sort_values(["symbol", "date"]).merge(tail, on="symbol", how="left")
    prev_close = new.groupby("symbol")["close"].shift(1).fillna(new["prev_hist_close"])
    new["overnight_gap_pct"] = (new["open"] / prev_close - 1.0) * 100
    crash_counts = new[new["overnight_gap_pct"] < -8.5].groupby("date")["symbol"].count()
    crash_dates = set(crash_counts[crash_counts >= 4].index)
    new["is_ex_dividend_gap"] = ((new["overnight_gap_pct"] < -10.2) & ~new["date"].isin(crash_dates)).astype(int)

    # 4. macro: refreshed from the source that matches the history; if a source is down, the last
    #    known value is carried forward so a world-market feed can never block a PSX day
    macro, macro_report = choose_macro_sources(history, end, strict=False)
    cal = pd.DataFrame(index=pd.date_range("2026-05-01", end, freq="D"))
    stale = []
    for col in MACRO_CANDIDATES:
        if col in macro:
            s = macro[col]
            cal[col] = s[~s.index.duplicated(keep="last")]
        else:
            known = pd.concat([history[["date", col]], base[["date", col]]]).dropna().drop_duplicates("date", keep="last")
            cal[col] = known.set_index("date")[col].reindex(cal.index)
            stale.append(col)
    cal = cal.ffill()
    new = new.merge(cal, left_on="date", right_index=True, how="left")

    new = new[history.columns.tolist()].sort_values(["symbol", "date"]).reset_index(drop=True)
    NEW_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    new.to_csv(NEW_BATCH_PATH, index=False)
    all_events.to_csv(CORPORATE_ACTIONS_PATH, index=False)

    added_days = sorted({str(pd.Timestamp(x).date()) for x in added["date"]})
    report = {
        "price_source": "official PSX Market Summary files",
        "history_cutoff": str(cutoff.date()),
        "new_batch_range": [str(new["date"].min().date()), str(new["date"].max().date())] if len(new) else None,
        "rows": int(len(new)),
        "symbols": int(new["symbol"].nunique()),
        "sessions_added": added_days,
        "official_psx_sessions_used": added_days,
        "days_without_file": no_file,  # holidays / weekends-off / today before the close
        "missing_symbols": missing_symbols,
        "dropped_incomplete_sessions": [],
        "corporate_actions_new": new_events.to_dict("records"),
        "corporate_actions_total": {k: int(v) for k, v in all_events["kind"].value_counts().items()},
        "macro_sources": macro_report,
        "macro_carried_forward": stale,
        "missing_macro_cells": int(new[list(MACRO_CANDIDATES)].isna().sum().sum()),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return new, report


# ----------------------------------------------------------------------------- psxdata API (kept, not used daily)
def build_new_batch_psxdata(end: str | None = None) -> tuple[pd.DataFrame, dict]:
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    history = pd.read_csv(HISTORY_PATH, parse_dates=["date"])
    cutoff = history["date"].max()

    prices = fetch_all_prices(OVERLAP_START, end)

    # 1. Consistency check: the API must reproduce the historical rows on the overlap window
    hist_overlap = history[history["date"] >= OVERLAP_START][["symbol", "date", "original_close"]]
    chk = hist_overlap.merge(prices[["symbol", "date", "close"]], on=["symbol", "date"], how="left")
    price_mismatch = float((chk["close"] / chk["original_close"] - 1.0).abs().max())

    # 2. Drop incomplete sessions (e.g. an intraday snapshot cached before the close): too few symbols,
    #    or a median volume far below the recent norm.
    new = prices[prices["date"] > cutoff].copy()
    coverage = new.groupby("date")["symbol"].nunique()
    med_vol = new.groupby("date")["volume"].median()
    norm_vol = med_vol.rolling(20, min_periods=5).median().shift(1)
    incomplete = coverage.index[(coverage < MIN_SYMBOLS_PER_SESSION) | (med_vol < MIN_VOLUME_RATIO * norm_vol)]
    new = new[~new["date"].isin(incomplete)]

    #    The official PSX closing file (Market Summary) is the source of truth for recent sessions: the
    #    psxdata cache can lag or hold an intraday snapshot. It replaces psxdata for the last
    #    RECENT_OFFICIAL_DAYS business days and for any session psxdata had incomplete or missing.
    official_dates = set(pd.bdate_range(end=pd.Timestamp(end), periods=RECENT_OFFICIAL_DAYS)) | set(incomplete)
    official_rows = []
    for d in sorted(x for x in official_dates if x > cutoff):
        day = pd.Timestamp(d).strftime("%Y-%m-%d")
        path = download_file(day, "market_summary", DAILY_DIR / day)
        if path is None:
            continue  # holiday, weekend, or not published yet
        ms = parse_market_summary(path)
        ms = ms[ms["symbol"].isin(KSE30_SYMBOLS)]
        if ms["symbol"].nunique() >= MIN_SYMBOLS_PER_SESSION:
            official_rows.append(ms[["symbol", "date", "open", "high", "low", "close", "volume"]].assign(is_anomaly=False))
    official_used = []
    if official_rows:
        official = pd.concat(official_rows, ignore_index=True)
        official_used = sorted({str(x.date()) for x in official["date"]})
        new = pd.concat([new[~new["date"].isin(official["date"])], official], ignore_index=True)
    incomplete = [d for d in incomplete if str(pd.Timestamp(d).date()) not in official_used]

    # 3. Same raw schema as stocks_with_macro.csv (no splits after the cutoff -> factor 1.0)
    for col in ("open", "high", "low", "close", "volume"):
        new[f"original_{col}"] = new[col]
    new["adjustment_factor"] = 1.0

    tail = history[history["date"] == cutoff][["symbol", "close"]].rename(columns={"close": "prev_hist_close"})
    new = new.sort_values(["symbol", "date"]).merge(tail, on="symbol", how="left")
    prev_close = new.groupby("symbol")["close"].shift(1).fillna(new["prev_hist_close"])
    new["overnight_gap_pct"] = (new["open"] / prev_close - 1.0) * 100
    crash_counts = new[new["overnight_gap_pct"] < -8.5].groupby("date")["symbol"].count()
    crash_dates = set(crash_counts[crash_counts >= 4].index)
    new["is_ex_dividend_gap"] = ((new["overnight_gap_pct"] < -10.2) & ~new["date"].isin(crash_dates)).astype(int)

    # 3. Macro from the source that matches the history, forward-filled over a daily calendar
    macro, macro_report = choose_macro_sources(history, end)
    cal = pd.DataFrame(index=pd.date_range("2026-05-01", end, freq="D"))
    for col, s in macro.items():
        cal[col] = s[~s.index.duplicated(keep="last")]
    cal = cal.ffill()
    new = new.merge(cal, left_on="date", right_index=True, how="left")

    new = new[history.columns.tolist()].sort_values(["symbol", "date"]).reset_index(drop=True)
    NEW_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    new.to_csv(NEW_BATCH_PATH, index=False)

    report = {
        "history_cutoff": str(cutoff.date()),
        "new_batch_range": [str(new["date"].min().date()), str(new["date"].max().date())],
        "rows": int(len(new)),
        "symbols": int(new["symbol"].nunique()),
        "overlap_max_price_mismatch": price_mismatch,
        "dropped_incomplete_sessions": [str(pd.Timestamp(d).date()) for d in incomplete],
        "official_psx_sessions_used": official_used,
        "macro_sources": macro_report,
        "missing_macro_cells": int(new[list(MACRO_CANDIDATES)].isna().sum().sum()),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return new, report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default=None, help="last date to fetch (default: today)")
    ap.add_argument("--source", choices=["official", "psxdata"], default=None,
                    help="price source (default: PRICE_SOURCE env, i.e. official PSX files)")
    args = ap.parse_args()
    _, rep = build_new_batch(args.end, args.source)
    print(json.dumps(rep, indent=2))
    print(f"Saved new batch to {NEW_BATCH_PATH}")
