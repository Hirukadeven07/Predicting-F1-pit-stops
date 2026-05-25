"""
Optuna-tuned LightGBM on feature-engineered v2 dataset.

Adds DART mode to the search space (often outperforms GBDT on AUC).
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED     = 42
DATA_DIR = Path("Data")
TARGET   = "PitNextLap"
N_TRIALS = 100
CV_FAST  = 3
CV_FULL  = 5

print("Loading feature-engineered v2 dataset...")
train_fe = pd.read_parquet(DATA_DIR / "train_fe2.parquet")
test_fe  = pd.read_parquet(DATA_DIR / "test_fe2.parquet")
print(f"  train : {train_fe.shape}   test : {test_fe.shape}")

DROP_COLS    = ["id", TARGET, "Driver", "Compound", "Race"]
FEATURE_COLS = [c for c in train_fe.columns if c not in DROP_COLS]

X      = train_fe[FEATURE_COLS].values
y      = train_fe[TARGET].astype(int).values
X_test = test_fe[FEATURE_COLS].values
ids    = test_fe["id"].values

neg = (y == 0).sum()
pos = (y == 1).sum()
scale_pos_weight = neg / pos
print(f"  Features : {len(FEATURE_COLS)}   Scale pos weight : {scale_pos_weight:.3f}")


# ── Optuna objective ──────────────────────────────────────────────────────────
def objective(trial: optuna.Trial) -> float:
    boosting = trial.suggest_categorical("boosting_type", ["gbdt", "dart"])

    params = dict(
        n_estimators        = trial.suggest_int("n_estimators", 300, 3000, step=100),
        learning_rate       = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        num_leaves          = trial.suggest_int("num_leaves", 31, 512),
        max_depth           = trial.suggest_int("max_depth", 4, 12),
        min_child_samples   = trial.suggest_int("min_child_samples", 10, 200),
        subsample           = trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree    = trial.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_alpha           = trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        reg_lambda          = trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        scale_pos_weight    = scale_pos_weight,
        boosting_type       = boosting,
        objective           = "binary",
        metric              = "auc",
        random_state        = SEED,
        n_jobs              = -1,
        verbose             = -1,
    )

    if boosting == "dart":
        params["drop_rate"] = trial.suggest_float("drop_rate", 0.05, 0.3)
        params["skip_drop"] = trial.suggest_float("skip_drop", 0.3, 0.7)

    cv = StratifiedKFold(n_splits=CV_FAST, shuffle=True, random_state=SEED)
    aucs = []
    for tr_idx, val_idx in cv.split(X, y):
        model = lgb.LGBMClassifier(**params)
        fit_kw = dict(
            eval_set=[(X[val_idx], y[val_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
        )
        if boosting == "dart":
            # DART ignores early stopping — cap iterations instead
            fit_kw = {}

        model.fit(X[tr_idx], y[tr_idx], **fit_kw)
        preds = model.predict_proba(X[val_idx])[:, 1]
        aucs.append(roc_auc_score(y[val_idx], preds))

    return float(np.mean(aucs))


# ── Run Optuna ────────────────────────────────────────────────────────────────
print(f"\nRunning Optuna search — {N_TRIALS} trials ({CV_FAST}-fold each)...")
study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=SEED),
    pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
)
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

best_params = study.best_params
best_auc_search = study.best_value
print(f"\nBest AUC (3-fold search) : {best_auc_search:.5f}")
print("Best params:")
for k, v in best_params.items():
    print(f"  {k:<25}: {v}")

# ── Full 5-fold CV with best params ──────────────────────────────────────────
print(f"\nFull {CV_FULL}-fold CV with best hyperparameters...")

boosting_type = best_params.get("boosting_type", "gbdt")
final_params = {
    **best_params,
    "scale_pos_weight" : scale_pos_weight,
    "objective"        : "binary",
    "metric"           : "auc",
    "random_state"     : SEED,
    "n_jobs"           : -1,
    "verbose"          : -1,
}

cv5        = StratifiedKFold(n_splits=CV_FULL, shuffle=True, random_state=SEED)
oof_preds  = np.zeros(len(X))
test_preds = np.zeros(len(X_test))
fold_aucs  = []

for fold, (tr_idx, val_idx) in enumerate(cv5.split(X, y), 1):
    model = lgb.LGBMClassifier(**final_params)

    if boosting_type == "dart":
        model.fit(X[tr_idx], y[tr_idx])
    else:
        model.fit(
            X[tr_idx], y[tr_idx],
            eval_set=[(X[val_idx], y[val_idx])],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)],
        )

    val_prob           = model.predict_proba(X[val_idx])[:, 1]
    oof_preds[val_idx] = val_prob
    test_preds        += model.predict_proba(X_test)[:, 1] / CV_FULL

    auc = roc_auc_score(y[val_idx], val_prob)
    fold_aucs.append(auc)
    print(f"  Fold {fold}  AUC = {auc:.5f}")

oof_auc = roc_auc_score(y, oof_preds)
print(f"\nOOF AUC     : {oof_auc:.5f}")
print(f"Mean CV AUC : {np.mean(fold_aucs):.5f} ± {np.std(fold_aucs):.5f}")

# ── Save ──────────────────────────────────────────────────────────────────────
np.save("lgbm_v2_oof_preds.npy",  oof_preds)
np.save("lgbm_v2_test_preds.npy", test_preds)

submission = pd.DataFrame({"id": ids, "PitNextLap": test_preds})
submission.to_csv("submission_lgbm_v2.csv", index=False)

print("\nSaved -> lgbm_v2_oof_preds.npy")
print("Saved -> lgbm_v2_test_preds.npy")
print("Saved -> submission_lgbm_v2.csv")

print("\n==== Optuna LightGBM v2 Summary ====")
print(f"  Trials         : {N_TRIALS}")
print(f"  Best search AUC: {best_auc_search:.5f}")
print(f"  Final OOF AUC  : {oof_auc:.5f}")
print(f"  vs baseline    : {oof_auc - 0.9420:+.5f} vs old LightGBM (0.9420)")
