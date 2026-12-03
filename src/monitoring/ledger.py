"""Live prediction ledger: record every morning's served predictions, score them against the official
PSX close, and keep a running scorecard of how the deployed system actually performs.

Flow (run by scripts/premarket.sh every weekday, after the data refresh and the drift/retrain step):
1. score   - for every recorded day without an outcome, find the next official PSX session
             (Market Summary file), compute each stock's actual move and label it with the same
             volatility-scaled UP / NEUTRAL / DOWN rule the model was trained on.
2. record  - save today's 30 served signals (what the API/website shows), with probabilities, model
             version, news sentiment and threshold. Files are write-once: a day is never overwritten.
3. scorecard - daily + cumulative metrics, per model version, against simple baselines on the same
             stock-days, with 95% intervals and an "early" flag until enough evidence exists.

Files: psx_historical_data/ledger/predictions_<as_of>.csv, scored_<as_of>.csv (DVC-tracked, S3-backed)
       reports/ledger_scorecard.json (served at /scorecard, exported to Prometheus)

    python -m src.monitoring.ledger all      # score pending days, record today, rebuild scorecard
    python -m src.monitoring.ledger score | record | scorecard
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

LEDGER_DIR = Path("psx_historical_data/ledger")
DAILY_DIR = Path("psx_historical_data/daily")
SCORECARD_PATH = Path("reports/ledger_scorecard.json")
API_URL = os.environ.get("API_URL", "http://localhost:8000")
MIN_TRADING_DAYS = 20  # below this the scorecard is flagged "early"
MIN_ACTIVE_CALLS = 200
BARRIER_FLOOR = 0.0075  # same labelling rule as training: B_t = max(0.0075, 0.60 * vol_20d)
BARRIER_VOL_MULT = 0.60


# ----------------------------------------------------------------------------- record
def _features_for(symbols: list[str], as_of: str) -> pd.DataFrame:
    """vol_20d / ret_5d for the as-of date (barrier and momentum baseline), from the feature files."""
    from src.monitoring.batch import COMBINED_FEATURES_PATH, NEW_FEATURES_PATH

    frames = [pd.read_parquet(p, columns=["symbol", "date", "vol_20d", "ret_5d"])
              for p in (NEW_FEATURES_PATH, COMBINED_FEATURES_PATH) if Path(p).exists()]
    df = pd.concat(frames).drop_duplicates(["symbol", "date"])
    df = df[(pd.to_datetime(df["date"]) == pd.Timestamp(as_of)) & df["symbol"].isin(symbols)]
    return df[["symbol", "vol_20d", "ret_5d"]]


def signals_to_rows(payload: dict[str, Any], recorded_at: str, source: str) -> pd.DataFrame:
    """Flatten an /signals/latest payload into one ledger row per stock."""
    as_of = payload["date"]
    model = payload.get("model") or {}
    rows = []
    for s in payload["signals"]:
        p = s["probabilities"]
        rows.append({
            "as_of": as_of, "symbol": s["symbol"], "close_as_of": s["close"],
            "p_down": p["DOWN"], "p_neutral": p["NEUTRAL"], "p_up": p["UP"],
            "model_signal": s["model_signal"], "final_signal": s["final_signal"], "confidence": s["confidence"],
            "e_tech": s["E_tech"], "sentiment": s.get("sentiment_S_t"), "c_t": s["C_t"],
            "veto": s["veto_triggered"], "threshold": (s.get("policy") or {}).get("conviction_threshold"),
            "model_version": model.get("version"), "model_type": model.get("model_type"),
            "recorded_at_utc": recorded_at, "source": source,
        })
    df = pd.DataFrame(rows)
    feats = _features_for(df["symbol"].tolist(), as_of)
    return df.merge(feats, on="symbol", how="left")


def record(payload: dict[str, Any] | None = None, source: str = "live-api") -> dict[str, Any]:
    """Save today's served signals; never overwrites an existing day."""
    if payload is None:
        resp = requests.get(f"{API_URL}/signals/latest", timeout=120)
        resp.raise_for_status()
        payload = resp.json()
    as_of = payload["date"]
    path = LEDGER_DIR / f"predictions_{as_of}.csv"
    if path.exists():
        return {"status": "exists", "as_of": as_of, "path": str(path)}
    rows = signals_to_rows(payload, datetime.now(timezone.utc).isoformat(timespec="seconds"), source)
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False)
    return {"status": "recorded", "as_of": as_of, "stocks": int(len(rows)), "path": str(path)}


# ----------------------------------------------------------------------------- score
def _next_session_close(as_of: str, max_days: int = 10) -> tuple[str, pd.DataFrame] | None:
    """First official PSX session after `as_of` (downloads the Market Summary if needed)."""
    from src.data.psx_files import download_file, parse_market_summary

    today = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None).normalize()
    for d in pd.bdate_range(pd.Timestamp(as_of) + pd.Timedelta(days=1), periods=max_days):
        if d > today:
            return None  # outcome not known yet
        day = d.strftime("%Y-%m-%d")
        path = download_file(day, "market_summary", DAILY_DIR / day)
        if path is not None:
            return day, parse_market_summary(path)
    return None


def label(ret: float, vol_20d: float) -> str:
    barrier = max(BARRIER_FLOOR, BARRIER_VOL_MULT * vol_20d)
    return "UP" if ret > barrier else "DOWN" if ret < -barrier else "NEUTRAL"


def score_day(pred: pd.DataFrame, session: str, closes: pd.DataFrame) -> pd.DataFrame:
    close = closes.set_index("symbol")["close"]
    out = pred.copy()
    out["session"] = session
    out["close_session"] = out["symbol"].map(close)
    base = out["close_as_of"]
    if "prev_close" in closes:  # bonus/split on the session: measure from PSX's adjusted previous close
        from src.data.fetch_new_batch import classify_adjustment

        psx_prev = out["symbol"].map(closes.set_index("symbol")["prev_close"])
        split = [classify_adjustment(a, b) == "split_or_bonus" for a, b in zip(base.astype(float), psx_prev.astype(float))]
        base = base.where(~pd.Series(split, index=out.index), psx_prev)
    out["ret"] = np.log(out["close_session"] / base)
    out["barrier"] = np.maximum(BARRIER_FLOOR, BARRIER_VOL_MULT * out["vol_20d"])
    out["actual"] = [label(r, v) if pd.notna(r) and pd.notna(v) else None for r, v in zip(out["ret"], out["vol_20d"])]
    out["momentum_signal"] = np.where(out["ret_5d"] > out["vol_20d"], "UP", np.where(out["ret_5d"] < -out["vol_20d"], "DOWN", "NEUTRAL"))
    return out.dropna(subset=["actual"])


def score_pending() -> list[dict[str, Any]]:
    done = []
    for pred_path in sorted(LEDGER_DIR.glob("predictions_*.csv")):
        as_of = pred_path.stem.split("_", 1)[1]
        scored_path = LEDGER_DIR / f"scored_{as_of}.csv"
        if scored_path.exists():
            continue
        nxt = _next_session_close(as_of)
        if nxt is None:
            continue
        session, closes = nxt
        scored = score_day(pd.read_csv(pred_path), session, closes)
        scored.to_csv(scored_path, index=False)
        done.append({"as_of": as_of, "session": session, "scored": int(len(scored))})
    return done


# ----------------------------------------------------------------------------- scorecard
def wilson(hits: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson interval for a proportion (robust for small n)."""
    if n == 0:
        return None
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _metrics(df: pd.DataFrame, col: str) -> dict[str, Any]:
    active = df[df[col] != "NEUTRAL"]
    hits = int((active[col] == active["actual"]).sum())
    direction = int((np.sign(active["ret"]) == np.where(active[col] == "UP", 1, -1)).sum())
    return {
        "accuracy": round(float((df[col] == df["actual"]).mean()), 4) if len(df) else None,
        "calls": int(len(active)),
        "call_rate": round(len(active) / len(df), 4) if len(df) else None,
        "calls_right": hits,
        "call_precision": round(hits / len(active), 4) if len(active) else None,
        "call_precision_95": wilson(hits, len(active)),
        "direction_right": direction,
        "direction_hit_rate": round(direction / len(active), 4) if len(active) else None,
    }


def build_scorecard() -> dict[str, Any]:
    files = sorted(LEDGER_DIR.glob("scored_*.csv"))
    recorded = sorted(p.stem.split("_", 1)[1] for p in LEDGER_DIR.glob("predictions_*.csv"))
    card: dict[str, Any] = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "recorded_days": recorded, "min_trading_days": MIN_TRADING_DAYS,
                            "min_calls": MIN_ACTIVE_CALLS}
    if not files:
        card.update(status="no scored days yet", trading_days=0)
        _write(card)
        return card
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    days = sorted(df["session"].unique())
    final = _metrics(df, "final_signal")
    card.update({
        "trading_days": len(days),
        "stock_days": int(len(df)),
        "first_session": days[0], "last_session": days[-1],
        "status": "early" if (len(days) < MIN_TRADING_DAYS or final["calls"] < MIN_ACTIVE_CALLS) else "established",
        "chance_call_precision": round(float((df["actual"] != "NEUTRAL").mean() / 2), 4),
        "final_signal": final,
        "model_call": _metrics(df, "model_signal"),
        "baseline_always_neutral": {"accuracy": round(float((df["actual"] == "NEUTRAL").mean()), 4)},
        "baseline_momentum": _metrics(df, "momentum_signal"),
        "by_model_version": {str(v): _metrics(g, "final_signal") for v, g in df.groupby("model_version")},
        # days rebuilt afterwards from that morning's saved inputs (e.g. the price feed was down), not served live
        "reconstructed_sessions": sorted(df.loc[df["source"] == "reconstructed", "session"].unique().tolist()),
        "daily": [
            {"session": s, "as_of": str(g["as_of"].iloc[0]), "model_version": str(g["model_version"].iloc[0]),
             "source": str(g["source"].iloc[0]),
             "market_avg_move_pct": round(float(g["ret"].mean() * 100), 2),
             "moved": int((g["actual"] != "NEUTRAL").sum()), **_metrics(g, "final_signal")}
            for s, g in df.groupby("session")
        ],
    })
    _write(card)
    return card


def _write(card: dict[str, Any]) -> None:
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["all", "score", "record", "scorecard"], nargs="?", default="all")
    a = ap.parse_args()
    out: dict[str, Any] = {}
    if a.action in ("all", "score"):
        out["scored"] = score_pending()
    if a.action in ("all", "record"):
        out["record"] = record()
    if a.action in ("all", "score", "scorecard"):
        card = build_scorecard()
        out["scorecard"] = {k: card.get(k) for k in ("status", "trading_days", "stock_days")}
        out["scorecard"]["final_signal"] = card.get("final_signal")
    print(json.dumps(out, indent=2, default=str))
