"""Tests for the live prediction ledger: write-once records, scoring rule, scorecard and its caveats."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pytest

from src.monitoring import ledger


def _payload(as_of: str = "2026-12-01") -> dict:
    sig = lambda sym, final, model, pu, pd_: {  # noqa: E731
        "symbol": sym, "close": 100.0, "probabilities": {"DOWN": pd_, "NEUTRAL": 1 - pu - pd_, "UP": pu},
        "model_signal": model, "final_signal": final, "confidence": max(pu, pd_, 1 - pu - pd_), "E_tech": pu - pd_,
        "sentiment_S_t": None, "C_t": 0.75 * (pu - pd_), "veto_triggered": False,
        "policy": {"conviction_threshold": 0.08, "neutral_cap": 0.5}}
    return {"date": as_of, "model": {"version": "2", "model_type": "CatBoost"},
            "signals": [sig("AAA", "UP", "UP", 0.45, 0.20), sig("BBB", "DOWN", "DOWN", 0.15, 0.50),
                        sig("CCC", "NEUTRAL", "NEUTRAL", 0.25, 0.25)]}


@pytest.fixture()
def tmp_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "LEDGER_DIR", tmp_path / "ledger")
    monkeypatch.setattr(ledger, "SCORECARD_PATH", tmp_path / "scorecard.json")
    monkeypatch.setattr(ledger, "_features_for", lambda syms, as_of: pd.DataFrame(
        {"symbol": syms, "vol_20d": [0.02] * len(syms), "ret_5d": [0.0] * len(syms)}))
    return tmp_path


def test_label_uses_the_training_barrier() -> None:
    assert ledger.label(0.02, 0.02) == "UP"        # barrier = max(0.0075, 0.6*0.02) = 0.012
    assert ledger.label(-0.02, 0.02) == "DOWN"
    assert ledger.label(0.010, 0.02) == "NEUTRAL"
    assert ledger.label(0.008, 0.001) == "UP"      # floor barrier 0.0075


def test_records_are_write_once(tmp_ledger) -> None:
    assert ledger.record(_payload())["status"] == "recorded"
    changed = _payload()
    changed["signals"][0]["final_signal"] = "DOWN"
    assert ledger.record(changed)["status"] == "exists"  # the morning record can never be rewritten
    saved = pd.read_csv(tmp_ledger / "ledger" / "predictions_2026-12-01.csv")
    assert saved.loc[saved.symbol == "AAA", "final_signal"].item() == "UP"


def test_scoring_and_scorecard(tmp_ledger) -> None:
    ledger.record(_payload())
    pred = pd.read_csv(tmp_ledger / "ledger" / "predictions_2026-12-01.csv")
    closes = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"], "close": [103.0, 101.0, 100.2]})
    scored = ledger.score_day(pred, "2026-12-02", closes)
    assert dict(zip(scored.symbol, scored.actual)) == {"AAA": "UP", "BBB": "NEUTRAL", "CCC": "NEUTRAL"}
    scored.to_csv(tmp_ledger / "ledger" / "scored_2026-12-01.csv", index=False)

    card = ledger.build_scorecard()
    f = card["final_signal"]
    assert card["trading_days"] == 1 and card["stock_days"] == 3
    assert f["calls"] == 2 and f["calls_right"] == 1 and f["direction_right"] == 1  # BBB DOWN but rose 1%
    assert card["status"] == "early"  # one day is never enough evidence
    lo, hi = f["call_precision_95"]
    assert lo < 0.5 < hi  # the interval is wide with 2 calls


def test_wilson_interval_narrows_with_more_evidence() -> None:
    small, large = ledger.wilson(3, 10), ledger.wilson(60, 200)
    assert (small[1] - small[0]) > (large[1] - large[0])
    assert ledger.wilson(0, 0) is None
