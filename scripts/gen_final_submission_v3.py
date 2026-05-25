"""
Improved ensemble v3 — raw probabilities, scipy-optimised weights.

Design decisions:
  1. No rank-averaging (v2 mistake). Raw probabilities preserve calibration.
  2. Scipy finds optimal weights for the 3 models with OOF data.
     - CatBoost 0.94644 + HistGBM 0.94510 -> blend OOF AUC 0.94673
     - LogReg gets 0 weight from optimizer (hurts the CB+HG blend)
  3. CB+HG optimised blend is then combined with LightGBM (no OOF available)
     using AUC^3 power weighting.
  4. XGBoost added with AUC^3 weight for model-family diversity.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize

DATA_DIR = Path("Data")
SEED     = 42

# ---------------------------------------------------------------------------
# Load ground truth (needed to evaluate OOF blend quality)
# ---------------------------------------------------------------------------
print("Loading train labels...")
train_fe = pd.read_parquet(DATA_DIR / "train_fe.parquet")
y_true   = train_fe["PitNextLap"].astype(int).values
print(f"  {len(y_true):,} rows")


def load_sub(path: Path) -> pd.Series:
    df = pd.read_csv(path).sort_values("id").reset_index(drop=True)
    return df.set_index("id")["PitNextLap"]


# ---------------------------------------------------------------------------
# Stage 1: scipy-optimise weights for models that have OOF predictions
# ---------------------------------------------------------------------------
print("\n-- Stage 1: OOF weight optimisation -----------------------------------")

cb_oof = np.load("catboost_oof_preds.npy")
hg_oof = np.load("histgbm_oof_preds.npy")
lr_oof = np.load("logreg_oof_preds.npy")

print(f"  CatBoost individual OOF AUC : {roc_auc_score(y_true, cb_oof):.5f}")
print(f"  HistGBM  individual OOF AUC : {roc_auc_score(y_true, hg_oof):.5f}")
print(f"  LogReg   individual OOF AUC : {roc_auc_score(y_true, lr_oof):.5f}")

oofs       = [cb_oof, hg_oof, lr_oof]
oof_names  = ["catboost", "histgbm", "logreg"]
n_oof      = len(oofs)

def neg_auc(w):
    blend = sum(w[i] * oofs[i] for i in range(n_oof))
    return -roc_auc_score(y_true, blend)

best_val, best_w = np.inf, None
for start in [[1/n_oof]*n_oof, [0.5,0.4,0.1], [0.6,0.3,0.1],
              [0.4,0.5,0.1], [0.7,0.2,0.1], [0.8,0.15,0.05]]:
    res = minimize(
        neg_auc, start, method="SLSQP",
        bounds=[(0.0, 1.0)] * n_oof,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    if res.fun < best_val:
        best_val, best_w = res.fun, res.x

opt_w      = best_w
opt_auc    = -best_val
opt_oof    = sum(opt_w[i] * oofs[i] for i in range(n_oof))

print("\n  Optimal OOF weights:")
for name, w in zip(oof_names, opt_w):
    print(f"    {name:<12}: {w:.4f}")
print(f"  Optimised OOF AUC           : {opt_auc:.5f}")

# Load test predictions for OOF models
cb_test = load_sub(Path("submission_catboost.csv"))
hg_test = load_sub(Path("submission_histgbm.csv"))
lr_test = load_sub(Path("submission_logreg.csv"))
test_subs = [cb_test, hg_test, lr_test]

ids          = sorted(cb_test.index)
opt_test_blend = pd.Series(0.0, index=ids)
for w, sub in zip(opt_w, test_subs):
    opt_test_blend += w * sub.reindex(ids)

# ---------------------------------------------------------------------------
# Stage 2: blend OOF-optimised ensemble with remaining models using AUC^3
# ---------------------------------------------------------------------------
print("\n-- Stage 2: blend with remaining models (AUC^3) -----------------------")

POWER = 3
# Treat the optimised blend as a meta-model with AUC = opt_auc
stage2 = {
    "oof_blend": (opt_auc,  opt_test_blend),
}
if Path("submission_lgbm.csv").exists():
    stage2["lgbm"]    = (0.9420, load_sub(Path("submission_lgbm.csv")))
if Path("submission_xgboost.csv").exists():
    stage2["xgboost"] = (0.8750, load_sub(Path("submission_xgboost.csv")))

raw_w  = {k: auc ** POWER for k, (auc, _) in stage2.items()}
total  = sum(raw_w.values())
norm_w = {k: v / total for k, v in raw_w.items()}

final = pd.Series(0.0, index=ids)
for k, (auc, preds) in stage2.items():
    final += norm_w[k] * preds.reindex(ids).fillna(preds.mean())

print("  Final blend weights:")
for k, (auc, _) in stage2.items():
    print(f"    {k:<12}: {norm_w[k]:.4f}  (AUC {auc:.5f})")

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
sub      = pd.DataFrame({"id": ids, "PitNextLap": final.values})
out_path = "submission_final_v3.csv"
sub.to_csv(out_path, index=False)

print(f"\nSaved  =>  {out_path}")
print(f"Rows       : {len(sub):,}")
print(f"Pred range : [{final.min():.4f}, {final.max():.4f}]")
print(f"Mean pred  : {final.mean():.4f}")
print(sub.head(10).to_string(index=False))

print("\n==== v3 Ensemble Summary ====")
print(f"  OOF-optimised models : {oof_names}")
print(f"  OOF blend AUC        : {opt_auc:.5f}")
print(f"  Final models         : {list(stage2.keys())}")
print(f"  Power                : {POWER}")
print(f"  Output               : {out_path}")
