"""Build features for the post-cutoff new batch with exactly the same code as the history.

History and new batch are concatenated *before* cleaning and feature building so the rolling
windows (20/50-day) at the start of July are warmed up with real June history, and the same
cleaning rules (USD/PKR bad ticks, ex-dividend gaps) apply to both.

Outputs
- psx_historical_data/combined_clean.csv          history + new batch, cleaned
- psx_historical_data/new_batch/features_new.parquet  feature rows dated after the cutoff
- psx_historical_data/combined_features.parquet   all labelled feature rows (history + new batch)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.clean_data import clean_macro_columns, flag_ex_dividend_gaps
from src.data.fetch_new_batch import CORPORATE_ACTIONS_PATH, HISTORY_PATH, NEW_BATCH_PATH
from src.features.build_features import FEATURE_COLUMNS, compute_features_and_labels

COMBINED_CLEAN_PATH = Path("psx_historical_data/combined_clean.csv")
NEW_FEATURES_PATH = Path("psx_historical_data/new_batch/features_new.parquet")
COMBINED_FEATURES_PATH = Path("psx_historical_data/combined_features.parquet")


def apply_corporate_actions(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust bonus/split events (detected from PSX's previous close) over history + new batch,
    with the history's convention: prices * factor, volume / factor. Cash dividends are left alone."""
    out = df.copy()
    for ev in events[events["kind"] == "split_or_bonus"].itertuples():
        m = (out["symbol"] == ev.symbol) & (out["date"] < pd.Timestamp(ev.ex_date))
        for col in ("open", "high", "low", "close"):
            out.loc[m, col] = out.loc[m, col] * ev.ratio
        out.loc[m, "volume"] = (out.loc[m, "volume"] / ev.ratio).round(0)
        out.loc[m, "adjustment_factor"] = out.loc[m, "adjustment_factor"] * ev.ratio
    return out


def build_new_batch_features(
    history_path: Path = HISTORY_PATH,
    new_batch_path: Path = NEW_BATCH_PATH,
    corporate_actions_path: Path = CORPORATE_ACTIONS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (new-batch feature rows, all labelled feature rows) and save both."""
    history = pd.read_csv(history_path, parse_dates=["date"])
    new = pd.read_csv(new_batch_path, parse_dates=["date"])
    cutoff = history["date"].max()

    combined = pd.concat([history, new], ignore_index=True)
    if Path(corporate_actions_path).exists():
        combined = apply_corporate_actions(combined, pd.read_csv(corporate_actions_path))
    combined, _ = clean_macro_columns(combined)
    combined = flag_ex_dividend_gaps(combined)
    COMBINED_CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(COMBINED_CLEAN_PATH, index=False)

    feats = compute_features_and_labels(combined, drop_Incomplete=False)
    feats = feats.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)

    new_feats = feats[feats["date"] > cutoff].reset_index(drop=True)
    labelled = feats.dropna(subset=["target_class"]).copy()
    labelled["target_class"] = labelled["target_class"].astype("int64")

    NEW_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_feats.to_parquet(NEW_FEATURES_PATH, index=False)
    labelled.to_parquet(COMBINED_FEATURES_PATH, index=False)
    return new_feats, labelled


if __name__ == "__main__":
    nf, lab = build_new_batch_features()
    print(f"New-batch feature rows: {len(nf):,} ({nf['date'].min().date()} -> {nf['date'].max().date()}), "
          f"labelled: {int(nf['target_class'].notna().sum()):,}")
    print(f"Combined labelled rows: {len(lab):,} ({lab['date'].min().date()} -> {lab['date'].max().date()})")
