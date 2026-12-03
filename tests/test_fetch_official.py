"""Daily prices from the official PSX files only: append, back-fill, skip, corporate actions, macro fallback."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pytest

from src.data import fetch_new_batch as fnb
from src.monitoring.batch import apply_corporate_actions

MACRO = ["brent_close", "usdpkr_close", "dxy_close"]


def _history(path: Path) -> None:
    rows = []
    for sym, px in (("AKBL", 100.0), ("UBL", 400.0)):
        for d in pd.bdate_range("2026-06-25", "2026-06-30"):
            rows.append({"symbol": sym, "date": d, "open": px, "high": px, "low": px, "close": px, "volume": 1000,
                         "is_anomaly": False, "original_open": px, "original_high": px, "original_low": px,
                         "original_close": px, "original_volume": 1000, "adjustment_factor": 1.0,
                         "overnight_gap_pct": 0.0, "is_ex_dividend_gap": 0,
                         "brent_close": 70.0, "usdpkr_close": 280.0, "dxy_close": 120.0})
    pd.DataFrame(rows).to_csv(path, index=False)


def _session(day: str, quotes: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """quotes: symbol -> (close, PSX previous close)."""
    return pd.DataFrame([{"date": pd.Timestamp(day), "symbol": s, "sector": "", "name": "", "open": c, "high": c,
                          "low": c, "close": c, "volume": 500, "prev_close": p} for s, (c, p) in quotes.items()])


@pytest.fixture()
def env(tmp_path, monkeypatch):
    _history(tmp_path / "hist.csv")
    monkeypatch.setattr(fnb, "HISTORY_PATH", tmp_path / "hist.csv")
    monkeypatch.setattr(fnb, "NEW_BATCH_DIR", tmp_path / "nb")
    monkeypatch.setattr(fnb, "NEW_BATCH_PATH", tmp_path / "nb" / "new.csv")
    monkeypatch.setattr(fnb, "CORPORATE_ACTIONS_PATH", tmp_path / "nb" / "ca.csv")
    monkeypatch.setattr(fnb, "REPORT_PATH", tmp_path / "report.json")
    monkeypatch.setattr(fnb, "DAILY_DIR", tmp_path / "daily")
    monkeypatch.setattr(fnb, "KSE30_SYMBOLS", ["AKBL", "UBL"])
    monkeypatch.setattr(fnb, "fetch_all_prices", lambda *a, **k: pytest.fail("psxdata API must not be called"))
    monkeypatch.setattr(fnb, "choose_macro_sources", lambda *a, **k: ({}, {}))  # every macro feed down
    files: dict[str, pd.DataFrame] = {}
    monkeypatch.setattr(fnb, "_official_session", lambda day: files.get(day))
    return files


def test_dividend_vs_bonus_classification() -> None:
    assert fnb.classify_adjustment(764.29, 691.79) == "dividend"         # POL, Rs 72.50 cash dividend
    assert fnb.classify_adjustment(107.56, 105.56) == "dividend"         # AKBL, Rs 2.00
    assert fnb.classify_adjustment(607.26, 303.63) == "split_or_bonus"   # MTL 1:1 bonus
    assert fnb.classify_adjustment(1751.45, 350.29) == "split_or_bonus"  # LUCK 5:1 split
    assert fnb.classify_adjustment(424.99, 424.99) is None


def test_appends_official_sessions_without_psxdata(env) -> None:
    env["2026-07-01"] = _session("2026-07-01", {"AKBL": (101.0, 100.0), "UBL": (404.0, 400.0)})
    # Jul 2 not published (server down / late) -> back-filled on the next run
    new, rep = fnb.build_new_batch_official("2026-07-02")
    assert rep["sessions_added"] == ["2026-07-01"] and rep["days_without_file"] == ["2026-07-02"]
    assert rep["macro_carried_forward"] == MACRO and rep["missing_macro_cells"] == 0  # macro feed down != blocked

    env["2026-07-02"] = _session("2026-07-02", {"AKBL": (102.0, 101.0)})  # UBL missing from the file
    env["2026-07-03"] = _session("2026-07-03", {"AKBL": (103.0, 102.0), "UBL": (405.0, 404.0)})
    new, rep = fnb.build_new_batch_official("2026-07-03")
    assert rep["sessions_added"] == ["2026-07-02", "2026-07-03"]
    assert rep["missing_symbols"] == {"2026-07-02": ["UBL"]}  # skipped that stock, kept the day
    assert len(new) == 5 and new["close"].tolist() == [101.0, 102.0, 103.0, 404.0, 405.0]
    assert list(new.columns) == list(pd.read_csv(fnb.HISTORY_PATH).columns)


def test_corporate_actions_logged_and_back_adjusted(env) -> None:
    env["2026-07-01"] = _session("2026-07-01", {"AKBL": (98.5, 98.0), "UBL": (201.0, 200.0)})  # Rs 2 div; 1:1 bonus
    new, rep = fnb.build_new_batch_official("2026-07-01")
    kinds = {e["symbol"]: e["kind"] for e in rep["corporate_actions_new"]}
    assert kinds == {"AKBL": "dividend", "UBL": "split_or_bonus"}

    hist = pd.read_csv(fnb.HISTORY_PATH, parse_dates=["date"])
    adj = apply_corporate_actions(pd.concat([hist, new], ignore_index=True), pd.read_csv(fnb.CORPORATE_ACTIONS_PATH))
    ubl = adj[adj["symbol"] == "UBL"].sort_values("date")
    assert ubl["close"].iloc[-2] == pytest.approx(200.0) and ubl["close"].iloc[-1] == 201.0  # no fake -50% crash
    assert ubl["volume"].iloc[0] == 2000
    akbl = adj[adj["symbol"] == "AKBL"]
    assert (akbl[akbl["date"] < "2026-07-01"]["close"] == 100.0).all()  # dividends left unadjusted
