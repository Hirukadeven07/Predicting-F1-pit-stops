"""
F1 Pit Stop Prediction — CatBoost
Symmetric (oblivious) trees + ordered boosting — a different boosting flavour
from both LightGBM and XGBoost.
"""
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
)
from catboost import CatBoostClassifier, Pool

sns.set_theme(style='darkgrid', palette='muted')
plt.rcParams['figure.dpi'] = 120

SEED     = 42
DATA_DIR = Path('Data')
TARGET   = 'PitNextLap'

# ── 1. Load engineered features ───────────────────────────────────────────────
print('Loading engineered features...')
train_fe = pd.read_parquet(DATA_DIR / 'train_fe.parquet')
test_fe  = pd.read_parquet(DATA_DIR / 'test_fe.parquet')
print(f'train_fe : {train_fe.shape}   test_fe : {test_fe.shape}')

# ── 2. Feature matrix ─────────────────────────────────────────────────────────
DROP_COLS    = ['id', TARGET, 'Driver', 'Compound', 'Race']
FEATURE_COLS = [c for c in train_fe.columns if c not in DROP_COLS]

X_train  = train_fe[FEATURE_COLS].copy()
y_train  = train_fe[TARGET].astype(int)
X_test   = test_fe[FEATURE_COLS].copy()
test_ids = test_fe['id'].values

print(f'Features : {len(FEATURE_COLS)}')
print(f'Class balance: {y_train.value_counts(normalize=True).round(4).to_dict()}')

# ── 3. CatBoost params ────────────────────────────────────────────────────────
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale_pos_weight = neg / pos
print(f'\nClass weight (neg/pos): {scale_pos_weight:.3f}')

cb_params = dict(
    iterations            = 2000,
    learning_rate         = 0.1,       # faster convergence
    depth                 = 6,         # shallower = faster per iteration
    l2_leaf_reg           = 3.0,
    bagging_temperature   = 0.5,       # CatBoost Bayesian bootstrap
    random_strength       = 1.0,
    border_count          = 64,        # fewer quantile borders = faster
    scale_pos_weight      = scale_pos_weight,
    eval_metric           = 'AUC',
    loss_function         = 'Logloss',
    random_seed           = SEED,
    thread_count          = -1,
    verbose               = False,
    early_stopping_rounds = 100,
    task_type             = 'CPU',
)

# ── 4. 5-Fold Stratified CV ───────────────────────────────────────────────────
cv          = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_preds   = np.zeros(len(X_train))
test_preds  = np.zeros(len(X_test))
fold_aucs   = []
best_iters  = []

print('\n-- Cross-Validation -------------------------------------------------')
for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
    X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

    train_pool = Pool(X_tr, y_tr)
    val_pool   = Pool(X_val, y_val)

    model = CatBoostClassifier(**cb_params)
    model.fit(train_pool, eval_set=val_pool)

    val_prob = model.predict_proba(X_val)[:, 1]
    oof_preds[val_idx] = val_prob
    test_preds += model.predict_proba(X_test)[:, 1] / 5

    auc = roc_auc_score(y_val, val_prob)
    fold_aucs.append(auc)
    best_iter = model.get_best_iteration()
    best_iters.append(best_iter)
    print(f'  Fold {fold}  AUC = {auc:.5f}  |  best iter = {best_iter}')

oof_auc = roc_auc_score(y_train, oof_preds)
print(f'\nOOF AUC     : {oof_auc:.5f}')
print(f'Mean CV AUC : {np.mean(fold_aucs):.5f} ± {np.std(fold_aucs):.5f}')

# ── 5. Best F1 threshold ──────────────────────────────────────────────────────
thresholds = np.arange(0.1, 0.9, 0.01)
f1_scores  = [f1_score(y_train, (oof_preds >= t).astype(int)) for t in thresholds]
best_thresh = thresholds[np.argmax(f1_scores)]
print(f'\nBest F1 threshold : {best_thresh:.2f}')
print(f'F1 @ threshold    : {max(f1_scores):.4f}')

# ── 6. Evaluation plots ───────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

RocCurveDisplay.from_predictions(y_train, oof_preds, ax=axes[0])
axes[0].set_title(f'ROC Curve  (AUC = {oof_auc:.4f})')

axes[1].plot(thresholds, f1_scores, linewidth=2)
axes[1].axvline(best_thresh, color='red', linestyle='--', label=f'Best = {best_thresh:.2f}')
axes[1].set_xlabel('Threshold')
axes[1].set_ylabel('F1 Score')
axes[1].set_title('F1 Score vs Decision Threshold')
axes[1].legend()

y_pred = (oof_preds >= best_thresh).astype(int)
cm = confusion_matrix(y_train, y_pred)
ConfusionMatrixDisplay(cm, display_labels=['No Pit', 'Pit']).plot(ax=axes[2], colorbar=False)
axes[2].set_title(f'Confusion Matrix  (threshold={best_thresh:.2f})')

plt.tight_layout()
plt.savefig('catboost_evaluation.png', dpi=150, bbox_inches='tight')
# plt.show()
print('Saved  ->  catboost_evaluation.png')

print('\n-- Classification Report --------------------------------------------')
print(classification_report(y_train, y_pred, target_names=['No Pit (0)', 'Pit (1)']))

# ── 7. Feature importance ─────────────────────────────────────────────────────
# Re-train one full model to get feature importance
full_pool   = Pool(X_train, y_train)
avg_best    = int(np.mean(best_iters) * 1.05)
final_model = CatBoostClassifier(**{**cb_params, 'iterations': avg_best, 'early_stopping_rounds': None})
print(f'\nFitting final model on full training data (iterations={avg_best}) for importance...')
final_model.fit(full_pool)

importance_df = pd.DataFrame({
    'Feature': FEATURE_COLS,
    'Importance': final_model.get_feature_importance(),
}).sort_values('Importance', ascending=False).reset_index(drop=True)

fig2, ax2 = plt.subplots(figsize=(10, 9))
sns.barplot(data=importance_df.head(25), x='Importance', y='Feature', palette='viridis', ax=ax2)
ax2.set_title('CatBoost Feature Importance — Top 25')
plt.tight_layout()
plt.savefig('catboost_feature_importance.png', dpi=150, bbox_inches='tight')
# plt.show()
print('Saved  ->  catboost_feature_importance.png')
print(importance_df.head(20).to_string(index=False))

# ── 8. Save OOF predictions for ensemble use ──────────────────────────────────
np.save('catboost_oof_preds.npy', oof_preds)
np.save('catboost_test_preds.npy', test_preds)

# ── 9. Submission ─────────────────────────────────────────────────────────────
submission = pd.DataFrame({'id': test_ids, 'PitNextLap': test_preds})
submission.to_csv('submission_catboost.csv', index=False)
print('\nSaved  ->  submission_catboost.csv')

# ── 10. Summary ───────────────────────────────────────────────────────────────
print('\n' + '=' * 55)
print('  CatBoost F1 Pit Stop Prediction — Final Results')
print('=' * 55)
print(f'  Features used   : {len(FEATURE_COLS)}')
print(f'  OOF ROC-AUC     : {oof_auc:.5f}')
print(f'  Mean CV AUC     : {np.mean(fold_aucs):.5f} ± {np.std(fold_aucs):.5f}')
print(f'  Best F1 thresh  : {best_thresh:.2f}')
print(f'  F1 @ threshold  : {max(f1_scores):.4f}')
print(f'  Top feature     : {importance_df.iloc[0]["Feature"]}')
print(f'  Submission file : submission_catboost.csv')
print('=' * 55)
