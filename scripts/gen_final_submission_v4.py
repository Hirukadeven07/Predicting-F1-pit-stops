"""
Ensemble v4 — scipy-optimised blend of all 4 OOF models,
then AUC^3 power-blend with LGBM (no OOF available).

Models with OOF preds (scipy-optimised):
  - CatBoost  (OOF AUC ~0.94644)
  - HistGBM   (OOF AUC ~0.94510)
  - Ridge     (OOF AUC computed from .npy)
  - LogReg    (OOF AUC computed from .npy)

Models without OOF (power-weighted fallback):
  - LightGBM  (known AUC 0.9420)
  - XGBoost   (known AUC 0.8750, included if present)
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

# ── Ground truth ──────────────────────────────────────────────────────────────
print("Loading train labels...")
train_fe = pd.read_parquet(DATA_DIR / "train_fe.parquet")
y_true   = train_fe["PitNextLap"].astype(int).values
n_train  = len(y_true)
print(f"  {n_train:,} rows, positive rate = {y_true.mean():.4f}")


def load_sub(path: Path) -> pd.Series:
    df = pd.read_csv(path).sort_values("id").reset_index(drop=True)
    return df.set_index("id")["PitNextLap"]


# ── Stage 1: scipy-optimise all models that have OOF preds ───────────────────
print("\n-- Stage 1: OOF optimisation (4 models) --------------------------------")

oof_models = {
    "catboost": ("catboost_oof_preds.npy", "catboost_test_preds.npy", "submission_catboost.csv"),
    "histgbm":  ("histgbm_oof_preds.npy",  "histgbm_test_preds.npy",  "submission_histgbm.csv"),
    "ridge":    ("ridge_oof_preds.npy",    "ridge_test_preds.npy",    "submission_ridge.csv"),
    "logreg":   ("logreg_oof_preds.npy",   "logreg_test_preds.npy",   "submission_logreg.csv"),
}

oofs, test_subs, oof_names = [], [], []
for name, (oof_npy, test_npy, csv_name) in oof_models.items():
    if not Path(oof_npy).exists():
        print(f"  {name:<12}: SKIP (OOF file missing)")
        continue
    oof  = np.load(oof_npy)
    # Use saved test preds if available, fall back to submission CSV
    if Path(test_npy).exists():
        test_pred = np.load(test_npy)
        # Wrap in Series with correct index for later alignment
        sub_csv = load_sub(Path(csv_name))
        test_series = pd.Series(test_pred, index=sub_csv.index)
    else:
        test_series = load_sub(Path(csv_name))

    auc = roc_auc_score(y_true, oof)
    print(f"  {name:<12}: OOF AUC = {auc:.5f}")
    oofs.append(oof)
    test_subs.append(test_series)
    oof_names.append(name)

n_oof = len(oofs)
assert n_oof >= 2, "Need at least 2 OOF models"


def neg_auc(w):
    blend = sum(w[i] * oofs[i] for i in range(n_oof))
    return -roc_auc_score(y_true, blend)


# Try multiple starting points to avoid local optima
starts = [[1 / n_oof] * n_oof]
if n_oof == 4:
    starts += [
        [0.45, 0.40, 0.10, 0.05],
        [0.50, 0.35, 0.10, 0.05],
        [0.40, 0.45, 0.10, 0.05],
        [0.50, 0.40, 0.05, 0.05],
        [0.60, 0.30, 0.07, 0.03],
        [0.35, 0.40, 0.15, 0.10],
    ]

best_val, best_w = np.inf, None
for start in starts:
    res = minimize(
        neg_auc, start, method="SLSQP",
        bounds=[(0.0, 1.0)] * n_oof,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-12, "maxiter": 3000},
    )
    if res.fun < best_val:
        best_val, best_w = res.fun, res.x

opt_w   = best_w
opt_auc = -best_val
print(f"\n  Optimal weights:")
for name, w in zip(oof_names, opt_w):
    print(f"    {name:<12}: {w:.4f}")
print(f"  Optimised OOF AUC: {opt_auc:.5f}")

# Build optimised test blend
ids = sorted(test_subs[0].index)
opt_test_blend = pd.Series(0.0, index=ids)
for w, ts in zip(opt_w, test_subs):
    opt_test_blend += w * ts.reindex(ids).fillna(ts.mean())

# ── Stage 2: power-blend optimised ensemble with LGBM (+ XGBoost) ────────────
print("\n-- Stage 2: power-blend with LGBM (AUC^3) ------------------------------")

POWER = 3
stage2 = {"oof_blend": (opt_auc, opt_test_blend)}

if Path("submission_lgbm.csv").exists():
    stage2["lgbm"]    = (0.9420, load_sub(Path("submission_lgbm.csv")))
    print("  lgbm          : included (known AUC 0.9420)")
if Path("submission_xgboost.csv").exists():
    stage2["xgboost"] = (0.8750, load_sub(Path("submission_xgboost.csv")))
    print("  xgboost       : included (known AUC 0.8750)")

raw_w  = {k: auc ** POWER for k, (auc, _) in stage2.items()}
total  = sum(raw_w.values())
norm_w = {k: v / total for k, v in raw_w.items()}

final = pd.Series(0.0, index=ids)
for k, (auc, preds) in stage2.items():
    final += norm_w[k] * preds.reindex(ids).fillna(preds.mean())

print("\n  Final blend weights:")
for k, (auc, _) in stage2.items():
    print(f"    {k:<14}: {norm_w[k]:.4f}  (AUC {auc:.5f})")

# ── Save ─────────────────────────────────────────────────────────────────────
out_path = "submission_final_v4.csv"
sub = pd.DataFrame({"id": ids, "PitNextLap": final.values})
sub.to_csv(out_path, index=False)

print(f"\nSaved  =>  {out_path}")
print(f"Rows       : {len(sub):,}")
print(f"Pred range : [{final.min():.6f}, {final.max():.6f}]")
print(f"Mean pred  : {final.mean():.6f}")
print(sub.head(10).to_string(index=False))

print("\n==== v4 Ensemble Summary ====")
print(f"  OOF-optimised models : {oof_names}")
print(f"  OOF blend AUC        : {opt_auc:.5f}")
print(f"  Final models         : {list(stage2.keys())}")
print(f"  Power (stage 2)      : {POWER}")
print(f"  Output               : {out_path}")
