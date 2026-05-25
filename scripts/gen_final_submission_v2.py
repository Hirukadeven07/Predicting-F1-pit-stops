"""
Improved ensemble submission — v2.

Changes vs v1 (gen_final_submission.py):
  - Adds CatBoost  (OOF AUC 0.94644, best single model)
  - Adds HistGBM   (OOF AUC 0.94510, 2nd best)
  - Rank-averages each model's predictions before blending
    (removes calibration differences; model with LogReg outputting [0,1]
    vs LightGBM [0.0002,0.9962] no longer biases the blend)
  - Raises power to 5 to strongly favor the top-3 models (~68% of weight)
  - Computes OOF AUC from saved .npy files where available
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

DATA_DIR = Path("Data")

# ── Known OOF AUCs (fallback when .npy not present) ─────────────────────────
KNOWN_AUC = {
    "lgbm":     0.9420,
    "xgboost":  0.8750,
    "bilstm":   0.8100,
}

# ── Load ground truth once ───────────────────────────────────────────────────
print("Loading train labels …")
train_fe = pd.read_parquet(DATA_DIR / "train_fe.parquet")
y_true   = train_fe["PitNextLap"].astype(int).values
n_train  = len(y_true)
print(f"  {n_train:,} training rows")


def load_sub(path: Path) -> pd.Series:
    df = pd.read_csv(path).sort_values("id").reset_index(drop=True)
    return df.set_index("id")["PitNextLap"]


def oof_auc(npy_path: Path) -> float:
    oof = np.load(str(npy_path))
    if len(oof) != n_train:
        raise ValueError(f"{npy_path}: expected {n_train} rows, got {len(oof)}")
    return roc_auc_score(y_true, oof)


def rank_avg(series: pd.Series) -> pd.Series:
    """Convert predictions to uniform-rank probabilities in (0, 1)."""
    ranks = rankdata(series.values, method="average")
    return pd.Series(ranks / (len(ranks) + 1), index=series.index)


# ── Model registry ───────────────────────────────────────────────────────────
# Each entry: (submission_csv, oof_npy or None)
MODELS = {
    "catboost": ("submission_catboost.csv", "catboost_oof_preds.npy"),
    "histgbm":  ("submission_histgbm.csv",  "histgbm_oof_preds.npy"),
    "lgbm":     ("submission_lgbm.csv",     None),
    "xgboost":  ("submission_xgboost.csv",  None),
    "logreg":   ("submission_logreg.csv",   "logreg_oof_preds.npy"),
}

predictions: dict[str, pd.Series] = {}
model_auc:   dict[str, float]     = {}

print("\n-- Model loading ----------------------------------------------------------")
for name, (csv_name, npy_name) in MODELS.items():
    csv_path = Path(csv_name)
    if not csv_path.exists():
        print(f"  {name:<12}: SKIP  ({csv_name} not found)")
        continue

    raw = load_sub(csv_path)
    predictions[name] = rank_avg(raw)  # rank-average immediately

    if npy_name and Path(npy_name).exists():
        auc = oof_auc(Path(npy_name))
    else:
        auc = KNOWN_AUC.get(name, 0.90)

    model_auc[name] = auc
    print(f"  {name:<12}: AUC {auc:.5f}  ({csv_name})"
          + (" [OOF computed]" if npy_name and Path(npy_name).exists() else " [known]"))

if not predictions:
    raise RuntimeError("No submission files found.")

# ── Power-scaled AUC weighting ───────────────────────────────────────────────
POWER = 5   # higher -> top models dominate more strongly
raw_w  = {k: model_auc[k] ** POWER for k in predictions}
total  = sum(raw_w.values())
norm_w = {k: v / total for k, v in raw_w.items()}

print("\n-- Ensemble weights (AUC^5, rank-averaged inputs) -------------------------")
for k, w in sorted(norm_w.items(), key=lambda x: -x[1]):
    print(f"  {k:<12}: {w:.4f}  (AUC {model_auc[k]:.5f})")

# ── Blend ────────────────────────────────────────────────────────────────────
ids     = sorted(next(iter(predictions.values())).index)
blended = pd.Series(0.0, index=ids)
for name, preds in predictions.items():
    blended += norm_w[name] * preds.reindex(ids).fillna(preds.mean())

sub      = pd.DataFrame({"id": ids, "PitNextLap": blended.values})
out_path = "submission_final_v2.csv"
sub.to_csv(out_path, index=False)

print(f"\nSaved  =>  {out_path}")
print(f"Rows       : {len(sub):,}")
print(f"Pred range : [{blended.min():.4f}, {blended.max():.4f}]")
print(f"Mean pred  : {blended.mean():.4f}")
print(sub.head(10).to_string(index=False))

print("\n==== v2 Ensemble Summary ====")
print(f"  Models     : {list(predictions.keys())}")
print(f"  Strategy   : rank-average -> AUC^{POWER} weighted blend")
print(f"  Output     : {out_path}")
print(f"  Key gain   : CatBoost (0.94644) + HistGBM (0.94510) now included")
