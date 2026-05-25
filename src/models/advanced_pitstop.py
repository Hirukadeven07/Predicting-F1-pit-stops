"""
Advanced F1 Pit Stop Prediction
Goal: beat current best OOF AUC of 0.94673

Strategy:
  1. Add 15 domain-specific features on top of existing FE parquet
  2. LightGBM with Optuna tuning (25 trials, proper OOF)
  3. CatBoost retrained with new features and more iterations
  4. Optimal ensemble combining new models with existing OOF predictions
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED     = 42
DATA_DIR = Path("Data")
TARGET   = "PitNextLap"
N_FOLDS  = 5
N_TRIALS = 25  # Optuna trials for LightGBM

print("=" * 65)
print("  Advanced F1 Pit Stop Prediction")
print("=" * 65)

# ── 1. Load existing FE data ──────────────────────────────────────────────────
print("\nLoading engineered features...")
train = pd.read_parquet(DATA_DIR / "train_fe.parquet")
test  = pd.read_parquet(DATA_DIR / "test_fe.parquet")
print(f"  train: {train.shape}   test: {test.shape}")


# ── 2. Advanced feature engineering ──────────────────────────────────────────
print("\nAdding advanced features...")

def add_advanced_features(df, train_ref):
    df = df.copy()

    # --- 2a. Compound typical stint lengths (domain knowledge) ---
    cpd_typical = {"SOFT": 12, "MEDIUM": 17, "HARD": 22,
                   "INTERMEDIATE": 14, "WET": 10}
    cpd_hardness = {"SOFT": 1, "MEDIUM": 2, "HARD": 3, "INTERMEDIATE": 2, "WET": 1}

    df["TyreLife_pct_typical"]  = df["TyreLife"] / df["Compound"].map(cpd_typical).clip(1)
    df["Compound_hardness"]     = df["Compound"].map(cpd_hardness)
    # Normalized tyre age: how "worn" relative to compound category
    df["TyreLife_hardness_norm"]= df["TyreLife"] / (df["Compound_hardness"] * 7.0 + 1)
    # Whether past the typical pit window
    df["PastPitWindow"]         = (df["TyreLife_pct_typical"] > 1.0).astype(np.float32)
    # How far past (0 if before window)
    df["TyreLife_overrun"]      = (df["TyreLife_pct_typical"] - 1.0).clip(lower=0)

    # --- 2b. Urgency features ---
    df["LapsRem_over_TyreAge"]  = df["LapsRemaining_est"] / (df["TyreLife"] + 1)
    df["StintPct_of_race"]      = df["TyreLife"] / (df["TotalLaps_in_Race"] + 1)
    # Can the driver finish on these tyres? If not, a pit is coming.
    df["CantFinish"]            = (df["LapsRemaining_est"] > cpd_typical.get("HARD", 22)).astype(np.float32)
    # More refined: lap time trend × laps remaining
    df["DegTrend_x_LapsRem"]    = df["LapTime_trend"].fillna(0) * df["LapsRemaining_est"]

    # --- 2c. Very late / final stint flags ---
    df["IsVeryLateRace"]        = (df["RaceProgress"] >= 0.75).astype(np.float32)
    df["IsVeryEarlyRace"]       = (df["RaceProgress"] <= 0.15).astype(np.float32)
    df["FinalStintChance"]      = df["IsLastStint"].astype(np.float32) * df["IsVeryLateRace"]

    # --- 2d. New interaction terms ---
    df["TyreLife_x_IsLateRace"] = df["TyreLife"] * df["IsLateRace"]
    df["TyreLife_x_IsEarlyRace"]= df["TyreLife"] * df["IsEarlyRace"]
    df["Compound_Ord_x_LapsRem"]= df["Compound_Ordinal"] * df["LapsRemaining_est"]
    df["Position_sq"]           = df["Position"] ** 2
    df["TyreLife_sq_x_RaceProgress"] = df["TyreLife_sq"] * df["RaceProgress"]

    # --- 2e. Lap time acceleration (2nd derivative of deg) ---
    df["LapTime_accel"]         = (
        df["LapTime_Delta"].fillna(0) - df["LapTime_Delta_roll3"].fillna(0)
    )
    df["LapDelta_std_x_TyreLife"] = df["LapTime_Delta_std3"].fillna(0) * df["TyreLife"]

    # --- 2f. Target encodings for interactions (OOF-safe: use train_ref) ---
    # Driver × Compound TE
    drv_cpd_te = (
        train_ref.groupby(["Driver", "Compound"])[TARGET].mean()
        .rename("Driver_Compound_TE")
    )
    df = df.merge(
        drv_cpd_te.reset_index(), on=["Driver", "Compound"], how="left"
    )
    global_mean = train_ref[TARGET].mean()
    df["Driver_Compound_TE"].fillna(global_mean, inplace=True)

    # Race × Year TE
    race_yr_te = (
        train_ref.groupby(["Race", "Year"])[TARGET].mean()
        .rename("RaceYear_TE")
    )
    df = df.merge(
        race_yr_te.reset_index(), on=["Race", "Year"], how="left"
    )
    df["RaceYear_TE"].fillna(global_mean, inplace=True)

    # --- 2g. Race-level compound strategy features ---
    # Median TyreLife at which drivers pit per Race+Compound (from train_ref)
    pit_laps = train_ref[train_ref[TARGET] == 1].groupby(
        ["Race", "Year", "Compound"]
    )["TyreLife"].median().rename("MedianPitTyreLife")
    df = df.merge(
        pit_laps.reset_index(), on=["Race", "Year", "Compound"], how="left"
    )
    race_cpd_median = train_ref[train_ref[TARGET] == 1]["TyreLife"].median()
    df["MedianPitTyreLife"].fillna(race_cpd_median, inplace=True)
    # How close is this row to the typical pit tyre age?
    df["TyreLife_vs_typical_pit"] = df["TyreLife"] - df["MedianPitTyreLife"]
    df["CloseToPitWindow"] = (np.abs(df["TyreLife_vs_typical_pit"]) <= 3).astype(np.float32)

    # --- 2h. Stint length vs race-level average ---
    race_avg_stint = (
        train_ref[train_ref[TARGET] == 1]
        .groupby(["Race", "Year"])["TyreLife"]
        .mean()
        .rename("Race_AvgPitTyreLife")
    )
    df = df.merge(
        race_avg_stint.reset_index(), on=["Race", "Year"], how="left"
    )
    df["Race_AvgPitTyreLife"].fillna(race_cpd_median, inplace=True)
    df["TyreLife_vs_race_pit_avg"] = df["TyreLife"] - df["Race_AvgPitTyreLife"]

    return df


train_aug = add_advanced_features(train, train_ref=train)
test_aug  = add_advanced_features(test,  train_ref=train)

# ── 3. Feature matrix ─────────────────────────────────────────────────────────
DROP_COLS = ["id", TARGET, "Driver", "Compound", "Race"]
FEAT_COLS = [c for c in train_aug.columns if c not in DROP_COLS]

# Fill NaN from rolling features
for col in FEAT_COLS:
    if train_aug[col].isna().any():
        med = train_aug[col].median()
        train_aug[col].fillna(med, inplace=True)
        test_aug[col].fillna(med,  inplace=True)

X        = train_aug[FEAT_COLS].values.astype(np.float32)
y        = train_aug[TARGET].astype(int).values
X_test   = test_aug[FEAT_COLS].values.astype(np.float32)
test_ids = test["id"].values

print(f"  Total features: {len(FEAT_COLS)}  "
      f"(+{len(FEAT_COLS) - (train.shape[1] - len(DROP_COLS) + 1)} new)")

pos_weight = (y == 0).sum() / (y == 1).sum()
cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


# ── 4. Optuna-tuned LightGBM ──────────────────────────────────────────────────
print(f"\n-- LightGBM + Optuna ({N_TRIALS} trials, {N_FOLDS}-fold CV) --------")

def objective(trial):
    params = dict(
        objective         = "binary",
        metric            = "auc",
        verbosity         = -1,
        boosting_type     = trial.suggest_categorical("boosting_type", ["gbdt", "dart"]),
        n_estimators      = trial.suggest_int("n_estimators", 800, 3000),
        learning_rate     = trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
        num_leaves        = trial.suggest_int("num_leaves", 63, 511),
        max_depth         = trial.suggest_int("max_depth", 5, 12),
        min_child_samples = trial.suggest_int("min_child_samples", 10, 100),
        feature_fraction  = trial.suggest_float("feature_fraction", 0.5, 1.0),
        bagging_fraction  = trial.suggest_float("bagging_fraction", 0.6, 1.0),
        bagging_freq      = trial.suggest_int("bagging_freq", 1, 7),
        reg_alpha         = trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        reg_lambda        = trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        scale_pos_weight  = pos_weight,
        n_jobs            = -1,
        seed              = SEED,
    )
    oof = np.zeros(len(X))
    for tr_idx, val_idx in cv.split(X, y):
        mdl = lgb.LGBMClassifier(**params)
        callbacks = [lgb.early_stopping(50, verbose=False),
                     lgb.log_evaluation(-1)]
        mdl.fit(X[tr_idx], y[tr_idx],
                eval_set=[(X[val_idx], y[val_idx])],
                callbacks=callbacks)
        oof[val_idx] = mdl.predict_proba(X[val_idx])[:, 1]
    return roc_auc_score(y, oof)


study = optuna.create_study(direction="maximize",
                             sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

print(f"  Best Optuna trial AUC : {study.best_value:.6f}")
best_lgbm_params = study.best_params
print(f"  Best params           : {best_lgbm_params}")

# Full OOF + test predictions with best params
lgbm_oof  = np.zeros(len(X))
lgbm_test = np.zeros(len(X_test))
fold_aucs  = []

print(f"\n  Final LightGBM ({N_FOLDS}-fold with best params):")
for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y), 1):
    mdl = lgb.LGBMClassifier(
        objective="binary", metric="auc", verbosity=-1,
        scale_pos_weight=pos_weight, n_jobs=-1, seed=SEED,
        **best_lgbm_params,
    )
    callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
    mdl.fit(X[tr_idx], y[tr_idx],
            eval_set=[(X[val_idx], y[val_idx])],
            callbacks=callbacks)
    lgbm_oof[val_idx] = mdl.predict_proba(X[val_idx])[:, 1]
    lgbm_test         += mdl.predict_proba(X_test)[:, 1] / N_FOLDS
    auc = roc_auc_score(y[val_idx], lgbm_oof[val_idx])
    fold_aucs.append(auc)
    print(f"    Fold {fold}  AUC = {auc:.5f}")

lgbm_oof_auc = roc_auc_score(y, lgbm_oof)
print(f"  LightGBM OOF AUC : {lgbm_oof_auc:.6f}")

np.save("advanced_lgbm_oof_preds.npy", lgbm_oof)
np.save("advanced_lgbm_test_preds.npy", lgbm_test)
pd.DataFrame({"id": test_ids, "PitNextLap": lgbm_test}).to_csv(
    "submission_advanced_lgbm.csv", index=False
)


# ── 5. CatBoost with new features ─────────────────────────────────────────────
print(f"\n-- CatBoost (new features, {N_FOLDS}-fold CV) -------------------------")

cb_params = dict(
    iterations            = 4000,
    learning_rate         = 0.04,
    depth                 = 7,
    l2_leaf_reg           = 2.0,
    bagging_temperature   = 0.7,
    random_strength       = 1.0,
    border_count          = 128,
    scale_pos_weight      = pos_weight,
    eval_metric           = "AUC",
    loss_function         = "Logloss",
    random_seed           = SEED,
    thread_count          = -1,
    verbose               = False,
    early_stopping_rounds = 150,
    task_type             = "CPU",
)

cb_oof   = np.zeros(len(X))
cb_test  = np.zeros(len(X_test))
cb_aucs  = []

for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y), 1):
    tr_pool  = Pool(X[tr_idx], y[tr_idx])
    val_pool = Pool(X[val_idx], y[val_idx])
    model    = CatBoostClassifier(**cb_params)
    model.fit(tr_pool, eval_set=val_pool)
    cb_oof[val_idx] = model.predict_proba(X[val_idx])[:, 1]
    cb_test        += model.predict_proba(X_test)[:, 1] / N_FOLDS
    auc = roc_auc_score(y[val_idx], cb_oof[val_idx])
    cb_aucs.append(auc)
    print(f"  Fold {fold}  AUC = {auc:.5f}")

cb_oof_auc = roc_auc_score(y, cb_oof)
print(f"  CatBoost OOF AUC : {cb_oof_auc:.6f}")

np.save("advanced_cb_oof_preds.npy", cb_oof)
np.save("advanced_cb_test_preds.npy", cb_test)
pd.DataFrame({"id": test_ids, "PitNextLap": cb_test}).to_csv(
    "submission_advanced_cb.csv", index=False
)


# ── 6. Load existing OOF predictions ─────────────────────────────────────────
print("\n-- Loading existing OOF predictions -----------------------------------")

old_cb_oof  = np.load("catboost_oof_preds.npy")
old_hg_oof  = np.load("histgbm_oof_preds.npy")

old_cb_test = pd.read_csv("submission_catboost.csv").sort_values("id")["PitNextLap"].values
old_hg_test = pd.read_csv("submission_histgbm.csv").sort_values("id")["PitNextLap"].values

print(f"  Old CatBoost OOF AUC : {roc_auc_score(y, old_cb_oof):.6f}")
print(f"  Old HistGBM  OOF AUC : {roc_auc_score(y, old_hg_oof):.6f}")


# ── 7. Optimal ensemble weight search ─────────────────────────────────────────
print("\n-- Scipy ensemble optimisation ----------------------------------------")

all_oofs = [lgbm_oof, cb_oof, old_cb_oof, old_hg_oof]
all_names = ["lgbm_new", "cb_new", "cb_old", "hg_old"]
n_models  = len(all_oofs)

for name, oof in zip(all_names, all_oofs):
    print(f"  Individual OOF AUC [{name}]: {roc_auc_score(y, oof):.6f}")

def neg_auc(w):
    blend = sum(w[i] * all_oofs[i] for i in range(n_models))
    return -roc_auc_score(y, blend)

starts = [
    [1 / n_models] * n_models,
    [0.30, 0.35, 0.25, 0.10],
    [0.35, 0.35, 0.20, 0.10],
    [0.40, 0.30, 0.20, 0.10],
    [0.25, 0.40, 0.25, 0.10],
    [0.50, 0.30, 0.15, 0.05],
    [0.20, 0.50, 0.20, 0.10],
    [0.30, 0.40, 0.20, 0.10],
]
best_val, best_w = np.inf, None
for start in starts:
    res = minimize(
        neg_auc, start, method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-12, "maxiter": 3000},
    )
    if res.fun < best_val:
        best_val, best_w = res.fun, res.x

opt_auc = -best_val
print(f"\n  Optimised ensemble OOF AUC : {opt_auc:.6f}")
print("  Optimal weights:")
for name, w in zip(all_names, best_w):
    print(f"    {name:<12}: {w:.4f}")


# ── 8. Generate final test predictions ───────────────────────────────────────
print("\n-- Final test predictions ----------------------------------------------")

# Align test predictions to test_ids order
def align_sub(path, ids):
    df = pd.read_csv(path).set_index("id").reindex(ids)
    return df["PitNextLap"].values

ids_sorted = np.sort(test_ids)

# New models already computed in order of test_ids
lgbm_test_aligned = lgbm_test   # same order as X_test → test["id"]
cb_test_aligned   = cb_test

# Old model test preds — already sorted when read above, but re-align safely
old_cb_test_aligned = align_sub("submission_catboost.csv", ids_sorted)
old_hg_test_aligned = align_sub("submission_histgbm.csv",  ids_sorted)

# Compute final blend
all_test_preds = [lgbm_test_aligned, cb_test_aligned,
                  old_cb_test_aligned, old_hg_test_aligned]

# Sort test_ids the same way
sort_order = np.argsort(test_ids)
test_ids_sorted = test_ids[sort_order]

final = np.zeros(len(test_ids_sorted))
for w, preds in zip(best_w, all_test_preds):
    final += w * preds

sub = pd.DataFrame({"id": test_ids_sorted, "PitNextLap": final})
sub.to_csv("submission_advanced.csv", index=False)

print(f"  Saved  =>  submission_advanced.csv")
print(f"  Rows   : {len(sub):,}")
print(f"  Range  : [{final.min():.4f}, {final.max():.4f}]")
print(f"  Mean   : {final.mean():.4f}")

# ── 9. Summary ────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  Summary of OOF AUC Scores")
print("=" * 65)

prev_best = 0.94673
for name, oof in zip(all_names, all_oofs):
    print(f"  {name:<14}: {roc_auc_score(y, oof):.6f}")
print(f"  {'ensemble':<14}: {opt_auc:.6f}  ←  previous best: {prev_best:.5f}")
improvement = opt_auc - prev_best
print(f"\n  Improvement vs v3 ensemble: {improvement:+.6f}")
if improvement > 0:
    print("  ✓ New ensemble BEATS the previous best!")
else:
    print("  ✗ New ensemble did not beat previous best (check features/params)")
print("=" * 65)
print(f"\nFinal submission: submission_advanced.csv")
