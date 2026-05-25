"""
F1 Pit Stop Prediction -- HistGradientBoostingClassifier
sklearn's histogram-based GBM: different implementation and regularization
from LightGBM/XGBoost/CatBoost. Native missing-value support, monotonic
constraints, and early stopping via a validation split.

Expected runtime: ~4-8 min on 439K rows x 50 features (5-fold CV).
"""
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
)
from sklearn.inspection import permutation_importance

sns.set_theme(style='darkgrid', palette='muted')
plt.rcParams['figure.dpi'] = 120

SEED     = 42
DATA_DIR = Path('Data')
TARGET   = 'PitNextLap'

# -- 1. Load engineered features -----------------------------------------------
print('Loading engineered features...')
train_fe = pd.read_parquet(DATA_DIR / 'train_fe.parquet')
test_fe  = pd.read_parquet(DATA_DIR / 'test_fe.parquet')
print(f'train_fe : {train_fe.shape}   test_fe : {test_fe.shape}')

# -- 2. Feature matrix ---------------------------------------------------------
DROP_COLS    = ['id', TARGET, 'Driver', 'Compound', 'Race']
FEATURE_COLS = [c for c in train_fe.columns if c not in DROP_COLS]

# HistGBM handles NaN natively — no fillna needed
X_train  = train_fe[FEATURE_COLS].values.astype(np.float32)
y_train  = train_fe[TARGET].astype(int).values
X_test   = test_fe[FEATURE_COLS].values.astype(np.float32)
test_ids = test_fe['id'].values

print(f'Features : {len(FEATURE_COLS)}')
neg = np.sum(y_train == 0)
pos = np.sum(y_train == 1)
print(f'Class balance  0={neg/len(y_train):.3f}  1={pos/len(y_train):.3f}')
print(f'Neg/Pos ratio  : {neg/pos:.3f}')

# -- 3. Model: HistGradientBoostingClassifier ----------------------------------
# Key differences vs LightGBM/XGB:
#   - sklearn's own binning (256 bins default)
#   - monotonic_cst not used here — kept simple for first run
#   - class_weight handles imbalance without sample_weight boilerplate
#   - early_stopping=True uses 10% of training data as internal val set

def make_model():
    return HistGradientBoostingClassifier(
        max_iter          = 800,
        learning_rate     = 0.05,
        max_depth         = 7,
        min_samples_leaf  = 40,
        l2_regularization = 0.1,
        max_bins          = 255,
        class_weight      = 'balanced',
        early_stopping    = True,
        validation_fraction = 0.1,
        n_iter_no_change  = 30,
        scoring           = 'roc_auc',
        random_state      = SEED,
    )

# -- 4. 5-Fold Stratified CV ---------------------------------------------------
cv         = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_preds  = np.zeros(len(X_train))
test_preds = np.zeros(len(X_test))
fold_aucs  = []
best_iters = []

print('\n-- HistGBM 5-Fold CV --------------------------------------------------')
for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
    y_tr, y_val = y_train[tr_idx], y_train[val_idx]

    model = make_model()
    model.fit(X_tr, y_tr)

    val_prob = model.predict_proba(X_val)[:, 1]
    oof_preds[val_idx] = val_prob
    test_preds += model.predict_proba(X_test)[:, 1] / 5

    auc = roc_auc_score(y_val, val_prob)
    fold_aucs.append(auc)
    n_iter = model.n_iter_
    best_iters.append(n_iter)
    print(f'  Fold {fold}  AUC = {auc:.5f}  iters = {n_iter}')

oof_auc = roc_auc_score(y_train, oof_preds)
print(f'\nOOF AUC     : {oof_auc:.5f}')
print(f'Mean CV AUC : {np.mean(fold_aucs):.5f} +/- {np.std(fold_aucs):.5f}')
print(f'Avg iters   : {np.mean(best_iters):.0f}')

# -- 5. Best F1 threshold ------------------------------------------------------
thresholds  = np.arange(0.05, 0.95, 0.01)
f1_scores   = [f1_score(y_train, (oof_preds >= t).astype(int)) for t in thresholds]
best_thresh = thresholds[np.argmax(f1_scores)]
print(f'Best F1 threshold : {best_thresh:.2f}')
print(f'F1 @ threshold    : {max(f1_scores):.4f}')

# -- 6. Evaluation plots -------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

RocCurveDisplay.from_predictions(y_train, oof_preds, ax=axes[0])
axes[0].set_title(f'HistGBM ROC (OOF AUC = {oof_auc:.4f})')

axes[1].plot(thresholds, f1_scores, linewidth=2)
axes[1].axvline(best_thresh, color='red', linestyle='--', label=f'Best={best_thresh:.2f}')
axes[1].set_xlabel('Threshold'); axes[1].set_ylabel('F1 Score')
axes[1].set_title('F1 Score vs Threshold'); axes[1].legend()

y_pred = (oof_preds >= best_thresh).astype(int)
cm = confusion_matrix(y_train, y_pred)
ConfusionMatrixDisplay(cm, display_labels=['No Pit', 'Pit']).plot(ax=axes[2], colorbar=False)
axes[2].set_title(f'Confusion Matrix (t={best_thresh:.2f})')

plt.tight_layout()
plt.savefig('histgbm_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved  =>  histgbm_evaluation.png')

print('\n-- Classification Report ----------------------------------------------')
print(classification_report(y_train, y_pred, target_names=['No Pit (0)', 'Pit (1)']))

# -- 7. Save OOF predictions and submission early (before optional plots) -----
np.save('histgbm_oof_preds.npy', oof_preds)
np.save('histgbm_test_preds.npy', test_preds)
sub = pd.DataFrame({'id': test_ids, 'PitNextLap': test_preds})
sub.to_csv('submission_histgbm.csv', index=False)
print('\nSaved  =>  submission_histgbm.csv  (early save)')

# -- 8. Feature importance via permutation importance (small val sample) ------
# HistGBM does not expose feature_importances_ directly; use permutation
# importance on a 10K-row stratified sample for speed.
from sklearn.inspection import permutation_importance

rng = np.random.default_rng(SEED)
sample_idx = rng.choice(len(X_train), size=min(10_000, len(X_train)), replace=False)
X_sample = X_train[sample_idx]
y_sample = y_train[sample_idx]

print('Computing permutation importance on 10K-row sample...')
result = permutation_importance(
    model, X_sample, y_sample,
    n_repeats=5, random_state=SEED, scoring='roc_auc', n_jobs=-1,
)
imp_df = pd.DataFrame({
    'Feature'   : FEATURE_COLS,
    'Importance': result.importances_mean,
    'Std'       : result.importances_std,
}).sort_values('Importance', ascending=False).reset_index(drop=True)

fig2, ax2 = plt.subplots(figsize=(10, 10))
top30 = imp_df.head(30)
ax2.barh(top30['Feature'][::-1], top30['Importance'][::-1], color='steelblue',
         xerr=top30['Std'][::-1], capsize=3)
ax2.set_title('HistGBM Permutation Importance (AUC) -- Top 30')
ax2.set_xlabel('Mean AUC decrease')
plt.tight_layout()
plt.savefig('histgbm_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved  =>  histgbm_feature_importance.png')
print(imp_df.head(20).to_string(index=False))


# -- 10. Summary ---------------------------------------------------------------
print('\n' + '=' * 58)
print('  HistGradientBoosting F1 Pit Stop -- Results')
print('=' * 58)
print(f'  Features used   : {len(FEATURE_COLS)}')
print(f'  OOF ROC-AUC     : {oof_auc:.5f}')
print(f'  Mean CV AUC     : {np.mean(fold_aucs):.5f} +/- {np.std(fold_aucs):.5f}')
print(f'  Best F1 thresh  : {best_thresh:.2f}')
print(f'  F1 @ threshold  : {max(f1_scores):.4f}')
print(f'  Avg tree iters  : {np.mean(best_iters):.0f}')
print(f'  Top feature     : {imp_df.iloc[0]["Feature"]}')
print(f'  Submission file : submission_histgbm.csv')
print('=' * 58)
