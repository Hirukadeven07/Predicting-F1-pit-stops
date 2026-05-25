"""
Level-2 Stacking Ensemble.

Meta-features = OOF predictions from all available models.
Meta-learner  = LightGBM (captures non-linear blending).
Final output  = meta-learner test predictions.

Models used as base learners (in order of priority):
  1. catboost_v2   (Optuna-tuned, fe2)
  2. histgbm       (OOF AUC 0.94510)
  3. lgbm_v2       (Optuna-tuned, fe2)
  4. catboost      (baseline, OOF AUC 0.94644)
  5. logreg        (adds diversity)
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

SEED     = 42
DATA_DIR = Path("Data")
TARGET   = "PitNextLap"

print("Loading ground truth...")
train_fe = pd.read_parquet(DATA_DIR / "train_fe2.parquet")
y_true   = train_fe[TARGET].astype(int).values
ids_test = pd.read_parquet(DATA_DIR / "test_fe2.parquet")["id"].values
n_train  = len(y_true)
n_test   = len(ids_test)
print(f"  Train rows : {n_train:,}   Test rows : {n_test:,}")


# ── Load base-learner predictions ─────────────────────────────────────────────
def load_sub(path: str) -> np.ndarray:
    df = pd.read_csv(path).sort_values("id").reset_index(drop=True)
    return df["PitNextLap"].values


MODELS = {
    "catboost_v2" : ("catboost_v2_oof_preds.npy",  "submission_catboost_v2.csv"),
    "lgbm_v2"     : ("lgbm_v2_oof_preds.npy",       "submission_lgbm_v2.csv"),
    "catboost"    : ("catboost_oof_preds.npy",       "submission_catboost.csv"),
    "histgbm"     : ("histgbm_oof_preds.npy",        "submission_histgbm.csv"),
    "logreg"      : ("logreg_oof_preds.npy",         "submission_logreg.csv"),
}

oof_meta  = {}
test_meta = {}
loaded    = []

print("\n-- Loading base learner predictions ------------------------------------")
for name, (oof_path, sub_path) in MODELS.items():
    if not Path(oof_path).exists():
        print(f"  {name:<15}: SKIP (OOF not found: {oof_path})")
        continue
    if not Path(sub_path).exists():
        print(f"  {name:<15}: SKIP (sub not found: {sub_path})")
        continue

    oof = np.load(oof_path)
    if len(oof) != n_train:
        print(f"  {name:<15}: SKIP (OOF length mismatch: {len(oof)} vs {n_train})")
        continue

    test = load_sub(sub_path)
    auc  = roc_auc_score(y_true, oof)
    oof_meta[name]  = oof
    test_meta[name] = test
    loaded.append(name)
    print(f"  {name:<15}: OOF AUC = {auc:.5f}")

if len(loaded) < 2:
    raise RuntimeError(f"Need at least 2 base learners, only found: {loaded}")

print(f"\nBase learners loaded : {loaded}")

# ── Build meta-feature matrices ───────────────────────────────────────────────
X_meta_train = np.column_stack([oof_meta[n]  for n in loaded])
X_meta_test  = np.column_stack([test_meta[n] for n in loaded])

print(f"\nMeta-feature matrix : train={X_meta_train.shape}  test={X_meta_test.shape}")


# ── Train meta-learner (LightGBM) with 5-fold CV ─────────────────────────────
print("\n-- Training LightGBM meta-learner (5-fold CV) -------------------------")

meta_params = dict(
    n_estimators      = 500,
    learning_rate     = 0.05,
    num_leaves        = 15,
    max_depth         = 4,
    min_child_samples = 50,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    reg_alpha         = 0.1,
    reg_lambda        = 1.0,
    scale_pos_weight  = (y_true == 0).sum() / (y_true == 1).sum(),
    objective         = "binary",
    metric            = "auc",
    random_state      = SEED,
    n_jobs            = -1,
    verbose           = -1,
)

cv5           = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
meta_oof      = np.zeros(n_train)
meta_test     = np.zeros(n_test)
fold_aucs     = []

for fold, (tr_idx, val_idx) in enumerate(cv5.split(X_meta_train, y_true), 1):
    model = lgb.LGBMClassifier(**meta_params)
    model.fit(
        X_meta_train[tr_idx], y_true[tr_idx],
        eval_set=[(X_meta_train[val_idx], y_true[val_idx])],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
    )
    val_prob             = model.predict_proba(X_meta_train[val_idx])[:, 1]
    meta_oof[val_idx]    = val_prob
    meta_test           += model.predict_proba(X_meta_test)[:, 1] / 5

    auc = roc_auc_score(y_true[val_idx], val_prob)
    fold_aucs.append(auc)
    print(f"  Fold {fold}  AUC = {auc:.5f}")

stack_oof_auc = roc_auc_score(y_true, meta_oof)
print(f"\nStack OOF AUC : {stack_oof_auc:.5f}")
print(f"Mean CV AUC   : {np.mean(fold_aucs):.5f} ± {np.std(fold_aucs):.5f}")


# ── Also compute a simple weighted-average baseline for comparison ─────────────
print("\n-- Weighted-average ensemble baseline ---------------------------------")
aucs_raw  = {n: roc_auc_score(y_true, oof_meta[n]) for n in loaded}
total_w   = sum(v ** 3 for v in aucs_raw.values())
wa_blend  = sum((aucs_raw[n] ** 3 / total_w) * oof_meta[n] for n in loaded)
wa_auc    = roc_auc_score(y_true, wa_blend)
print(f"  Weighted-average OOF AUC : {wa_auc:.5f}")
print(f"  Stack vs weighted avg    : {stack_oof_auc - wa_auc:+.5f}")


# ── Save ──────────────────────────────────────────────────────────────────────
np.save("stack_oof_preds.npy",  meta_oof)
np.save("stack_test_preds.npy", meta_test)

submission = pd.DataFrame({"id": ids_test, "PitNextLap": meta_test})
submission.to_csv("submission_stack.csv", index=False)

print("\nSaved -> stack_oof_preds.npy")
print("Saved -> stack_test_preds.npy")
print("Saved -> submission_stack.csv")

print("\n==== Stacking Ensemble Summary ====")
print(f"  Base learners     : {loaded}")
print(f"  Meta-learner      : LightGBM (shallow, regularised)")
print(f"  Stack OOF AUC     : {stack_oof_auc:.5f}")
print(f"  WA baseline AUC   : {wa_auc:.5f}")
print(f"  Gain from stacking: {stack_oof_auc - wa_auc:+.5f}")
