"""
Feature Engineering v2 — pit window distance features.

New features added on top of train_fe / test_fe:
  - PitWindow_p25 / p50 / p75  : per-Race+Compound TyreLife percentiles at pit stop
  - TyreLife_vs_p25/p50/p75    : TyreLife minus each percentile
  - InPitWindow                 : 1 if TyreLife in [p25, p75] for this Race+Compound
  - DistFromPitWindow_Center    : TyreLife - p50 (negative = not yet in window)
  - TyreLife_PctOfWindow        : TyreLife / p50 (how far through the typical window)
  - PitWindowUrgency            : max(0, TyreLife - p75) / p75 (past the window)
  - ExpectedPitLap              : p50 for this Race+Compound (static context)

All statistics computed from train pit stops only (PitStop == 1, TyreLife >= 2)
to avoid leakage. Test rows are mapped via the same lookup table.
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("Data")

print("Loading datasets...")
train_fe = pd.read_parquet(DATA_DIR / "train_fe.parquet")
test_fe  = pd.read_parquet(DATA_DIR / "test_fe.parquet")
train_raw = pd.read_csv(DATA_DIR / "train.csv")

print(f"  train_fe : {train_fe.shape}")
print(f"  test_fe  : {test_fe.shape}")

# ── Build pit window lookup from raw train pit laps ───────────────────────────
# Use TyreLife >= 2 to filter out late-entry/restart pit stops (tyre life = 1)
pit_laps = train_raw[(train_raw["PitStop"] == 1) & (train_raw["TyreLife"] >= 2)].copy()

pw = (
    pit_laps.groupby(["Race", "Compound"])["TyreLife"]
    .agg(
        PitWindow_p25=lambda x: x.quantile(0.25),
        PitWindow_p50=lambda x: x.quantile(0.50),
        PitWindow_p75=lambda x: x.quantile(0.75),
        PitWindow_count="count",
    )
    .reset_index()
)

# Also compute compound-level fallbacks (for Race+Compound combos with few observations)
pw_compound = (
    pit_laps.groupby("Compound")["TyreLife"]
    .agg(
        PitWindow_p25_cpd=lambda x: x.quantile(0.25),
        PitWindow_p50_cpd=lambda x: x.quantile(0.50),
        PitWindow_p75_cpd=lambda x: x.quantile(0.75),
    )
    .reset_index()
)

print(f"\nPit window lookup rows : {len(pw)}")
print(pw.head(10).to_string(index=False))


def add_pit_window_features(df: pd.DataFrame, pw_df: pd.DataFrame, pw_cpd: pd.DataFrame) -> pd.DataFrame:
    """Merge pit-window stats into df and derive distance features."""
    df = df.copy()

    # Primary join: Race + Compound
    df = df.merge(pw_df, on=["Race", "Compound"], how="left")

    # Compound-level fallback for missing Race+Compound pairs
    df = df.merge(pw_cpd, on="Compound", how="left")

    # Fill missing primary values with compound-level fallback
    for col in ["PitWindow_p25", "PitWindow_p50", "PitWindow_p75"]:
        cpd_col = col + "_cpd"
        df[col] = df[col].fillna(df[cpd_col])

    df.drop(columns=[c for c in df.columns if c.endswith("_cpd")], inplace=True)
    df["PitWindow_count"] = df["PitWindow_count"].fillna(0)

    # Global fallbacks if still missing
    global_p25 = pit_laps["TyreLife"].quantile(0.25)
    global_p50 = pit_laps["TyreLife"].quantile(0.50)
    global_p75 = pit_laps["TyreLife"].quantile(0.75)
    df["PitWindow_p25"] = df["PitWindow_p25"].fillna(global_p25)
    df["PitWindow_p50"] = df["PitWindow_p50"].fillna(global_p50)
    df["PitWindow_p75"] = df["PitWindow_p75"].fillna(global_p75)

    tl = df["TyreLife"]
    p25 = df["PitWindow_p25"]
    p50 = df["PitWindow_p50"]
    p75 = df["PitWindow_p75"]

    df["TyreLife_vs_p25"]          = tl - p25
    df["TyreLife_vs_p50"]          = tl - p50
    df["TyreLife_vs_p75"]          = tl - p75
    df["InPitWindow"]              = ((tl >= p25) & (tl <= p75)).astype(int)
    df["DistFromPitWindow_Center"] = tl - p50
    df["TyreLife_PctOfWindow"]     = (tl / p50.clip(lower=1)).clip(upper=3.0)
    df["PitWindowUrgency"]         = ((tl - p75) / p75.clip(lower=1)).clip(lower=0, upper=3.0)

    # How many laps until the pit window centre (negative = not there yet)
    df["LapsToWindowCenter"] = p50 - tl

    return df


print("\nAdding pit window features to train_fe...")
train_fe2 = add_pit_window_features(train_fe, pw, pw_compound)

print("Adding pit window features to test_fe...")
test_fe2  = add_pit_window_features(test_fe,  pw, pw_compound)

new_cols = [
    "PitWindow_p25", "PitWindow_p50", "PitWindow_p75", "PitWindow_count",
    "TyreLife_vs_p25", "TyreLife_vs_p50", "TyreLife_vs_p75",
    "InPitWindow", "DistFromPitWindow_Center", "TyreLife_PctOfWindow",
    "PitWindowUrgency", "LapsToWindowCenter",
]

print(f"\nNew features added : {len(new_cols)}")
print(f"train_fe2 shape : {train_fe2.shape}")
print(f"test_fe2  shape : {test_fe2.shape}")

# Sanity check: InPitWindow rate when PitStop == 1 should be higher than baseline
if "PitStop" in train_fe2.columns:
    pit_mask   = train_fe2["PitNextLap"] == 1
    in_window  = train_fe2.loc[pit_mask, "InPitWindow"].mean()
    all_window = train_fe2["InPitWindow"].mean()
    print(f"\nInPitWindow rate (all rows)       : {all_window:.3f}")
    print(f"InPitWindow rate (pit next lap=1) : {in_window:.3f}   (should be higher)")

print("\nNull check on new features:")
nulls = train_fe2[new_cols].isnull().sum()
if nulls.any():
    print(nulls[nulls > 0])
else:
    print("  No nulls.")

# ── Save ──────────────────────────────────────────────────────────────────────
train_fe2.to_parquet(DATA_DIR / "train_fe2.parquet", index=False)
test_fe2.to_parquet(DATA_DIR  / "test_fe2.parquet",  index=False)
print("\nSaved -> Data/train_fe2.parquet")
print("Saved -> Data/test_fe2.parquet")

print("\n=== Feature Engineering v2 Complete ===")
print(f"  Features v1 : {train_fe.shape[1]}")
print(f"  Features v2 : {train_fe2.shape[1]}  (+{train_fe2.shape[1]-train_fe.shape[1]} new)")
