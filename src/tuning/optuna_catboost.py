"""
Optuna-tuned CatBoost on feature-engineered v2 dataset.

Strategy:
  - 3-fold CV during Optuna search (fast) over 100 trials
  - Best hyperparams re-evaluated with full 5-fold CV
  - OOF and test predictions saved for stacking
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import optuna
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier, Pool

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED     = 42
DATA_DIR = Path("Data")
TARGET   = "PitNextLap"
N_TRIALS = 100
CV_FAST  = 3   # folds during Optuna search
CV_FULL  = 5   # folds for final evaluation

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
    params = dict(
        iterations            = trial.suggest_int("iterations", 500, 3000, step=250),
        learning_rate         = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        depth                 = trial.suggest_int("depth", 4, 10),
        l2_leaf_reg           = trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
        bagging_temperature   = trial.suggest_float("bagging_temperature", 0.0, 1.0),
        random_strength       = trial.suggest_float("random_strength", 0.1, 3.0, log=True),
        border_count          = trial.suggest_categorical("border_count", [64, 128, 254]),
        min_data_in_leaf      = trial.suggest_int("min_data_in_leaf", 1, 100),
        scale_pos_weight      = scale_pos_weight,
        eval_metric           = "AUC",
        loss_function         = "Logloss",
        random_seed           = SEED,
        thread_count          = -1,
        verbose               = False,
        early_stopping_rounds = 50,
        task_type             = "CPU",
    )

    cv = StratifiedKFold(n_splits=CV_FAST, shuffle=True, random_state=SEED)
    aucs = []
    for tr_idx, val_idx in cv.split(X, y):
        model = CatBoostClassifier(**params)
        model.fit(
            Pool(X[tr_idx], y[tr_idx]),
            eval_set=Pool(X[val_idx], y[val_idx]),
        )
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

final_params = {
    **best_params,
    "scale_pos_weight"     : scale_pos_weight,
    "eval_metric"          : "AUC",
    "loss_function"        : "Logloss",
    "random_seed"          : SEED,
    "thread_count"         : -1,
    "verbose"              : False,
    "early_stopping_rounds": 100,
    "task_type"            : "CPU",
}

cv5          = StratifiedKFold(n_splits=CV_FULL, shuffle=True, random_state=SEED)
oof_preds    = np.zeros(len(X))
test_preds   = np.zeros(len(X_test))
fold_aucs    = []
best_iters   = []

for fold, (tr_idx, val_idx) in enumerate(cv5.split(X, y), 1):
    model = CatBoostClassifier(**final_params)
    model.fit(
        Pool(X[tr_idx], y[tr_idx]),
        eval_set=Pool(X[val_idx], y[val_idx]),
    )
    val_prob           = model.predict_proba(X[val_idx])[:, 1]
    oof_preds[val_idx] = val_prob
    test_preds        += model.predict_proba(X_test)[:, 1] / CV_FULL

    auc = roc_auc_score(y[val_idx], val_prob)
    fold_aucs.append(auc)
    best_iter = model.get_best_iteration()
    best_iters.append(best_iter)
    print(f"  Fold {fold}  AUC = {auc:.5f}  best_iter = {best_iter}")

oof_auc = roc_auc_score(y, oof_preds)
print(f"\nOOF AUC     : {oof_auc:.5f}")
print(f"Mean CV AUC : {np.mean(fold_aucs):.5f} ± {np.std(fold_aucs):.5f}")

# ── Save ──────────────────────────────────────────────────────────────────────
np.save("catboost_v2_oof_preds.npy",  oof_preds)
np.save("catboost_v2_test_preds.npy", test_preds)

submission = pd.DataFrame({"id": ids, "PitNextLap": test_preds})
submission.to_csv("submission_catboost_v2.csv", index=False)

print("\nSaved -> catboost_v2_oof_preds.npy")
print("Saved -> catboost_v2_test_preds.npy")
print("Saved -> submission_catboost_v2.csv")

print("\n==== Optuna CatBoost v2 Summary ====")
print(f"  Trials         : {N_TRIALS}")
print(f"  Best search AUC: {best_auc_search:.5f}")
print(f"  Final OOF AUC  : {oof_auc:.5f}")
print(f"  vs baseline    : {oof_auc - 0.94644:+.5f} vs old CatBoost (0.94644)")
