"""Rebuild a missed ledger day (e.g. the price feed was down that morning) from point-in-time inputs.

Uses only what existed that morning: features up to the as-of close, the current champion (check it is the
model that was serving then), and that morning's news snapshot from the S3 backup
(backups/snapshots/<morning>/reports/premarket_latest.json). The day is recorded with source="reconstructed"
and labelled "rebuilt" on the scorecard. Always run `compare` on a day that was recorded live first:
on 2026-12-03 the rebuild of Dec 2 matched the live record exactly (all 30 stocks, every probability).

    docker compose run --rm trainer python scripts/reconstruct_day.py <as_of> <snapshot.json> compare|record
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/app")
from src.api import serving
from src.features.build_features import FEATURE_COLUMNS
from src.monitoring import ledger
from src.nlp.entity_mapper import KSE30_SYMBOLS

as_of, snap_path, mode = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
serving.PREMARKET_SNAPSHOT = snap_path  # that morning's news snapshot, not today's
snap = json.loads(snap_path.read_text(encoding="utf-8"))
serving.CHAMPION.ensure_loaded()
print("model:", serving.CHAMPION.info.get("version"), "| snapshot trading_day:", snap.get("trading_day"),
      "generated:", snap.get("generated_at_pkt"))

rows = []
for sym in KSE30_SYMBOLS:
    row = serving.FEATURES.row(sym, as_of)
    ctx = serving.premarket_context(sym) or {}
    s_t = (ctx.get("sentiment") or {}).get("S_t")
    res = serving.predict_features({c: float(row[c]) for c in FEATURE_COLUMNS}, sentiment=s_t, top_k=3)
    rows.append({"symbol": sym, "close": float(row["close"]), **res})
payload = {"date": as_of, "model": serving.CHAMPION.info, "signals": rows}

if mode == "compare":
    live = pd.read_csv(ledger.LEDGER_DIR / f"predictions_{as_of}.csv").set_index("symbol")
    rec = ledger.signals_to_rows(payload, "x", "x").set_index("symbol").loc[live.index]
    for c in ("close_as_of", "p_down", "p_neutral", "p_up", "sentiment", "c_t"):
        d = (rec[c].astype(float) - live[c].astype(float)).abs()
        print(f"{c:12s} max abs diff {d.max():.6f}")
    for c in ("model_signal", "final_signal"):
        print(f"{c:12s} mismatches: {int((rec[c] != live[c]).sum())}")
else:
    print(json.dumps(ledger.record(payload, source="reconstructed"), indent=2))
    df = pd.read_csv(ledger.LEDGER_DIR / f"predictions_{as_of}.csv")
    print(df[(df.final_signal != "NEUTRAL") | (df.model_signal != "NEUTRAL")][["symbol", "model_signal", "final_signal", "close_as_of"]])
