"""
F1 Pit Stop Prediction -- Random Forest
Bagging of deep decision trees -- fundamentally different from gradient boosting.
Handles class imbalance via class_weight='balanced_subsample' which scales
weights per-bootstrap-sample.
"""
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
)

sns.set_theme(style='darkgrid', palette='muted')
plt.rcParams['figure.dpi'] = 120

SEED     = 42
DATA_DIR = Path('Data')
TARGET   = 'PitNextLap'

# -- 1. Load engineered features ----------------------------------------------
print('Loading engineered features...')
train_fe = pd.read_parquet(DATA_DIR / 'train_fe.parquet')
test_fe  = pd.read_parquet(DATA_DIR / 'test_fe.parquet')
print(f'train_fe : {train_fe.shape}   test_fe : {test_fe.shape}')

# -- 2. Feature matrix --------------------------------------------------------
DROP_COLS    = ['id', TARGET, 'Driver', 'Compound', 'Race']
FEATURE_COLS = [c for c in train_fe.columns if c not in DROP_COLS]

X_train  = train_fe[FEATURE_COLS].fillna(0).values
y_train  = train_fe[TARGET].astype(int).values
X_test   = test_fe[FEATURE_COLS].fillna(0).values
test_ids = test_fe['id'].values

print(f'Features : {len(FEATURE_COLS)}')
print(f'Class balance: 0={np.mean(y_train==0):.3f}  1={np.mean(y_train==1):.3f}')

# -- 3. Model params ----------------------------------------------------------
rf_params = dict(
    n_estimators      = 150,
    max_depth         = 10,           # capped depth: fast training, ~1024 leaves max
    min_samples_leaf  = 50,
    max_features      = 'sqrt',       # standard RF: sqrt(p) features per split
    class_weight      = 'balanced_subsample',  # per-bootstrap class weights
    n_jobs            = -1,
    random_state      = SEED,
    oob_score         = False,
)

# ExtraTrees: random split thresholds — typically 3-5x faster than RF per tree
et_params = dict(
    n_estimators      = 150,
    max_depth         = 10,
    min_samples_leaf  = 50,
    max_features      = 'sqrt',
    class_weight      = 'balanced_subsample',
    n_jobs            = -1,
    random_state      = SEED,
)

# -- 4. 5-Fold Stratified CV --------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

print('\n-- Random Forest 5-Fold CV ------------------------------------------')
rf_oof   = np.zeros(len(X_train))
rf_test  = np.zeros(len(X_test))
rf_aucs  = []

for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
    y_tr, y_val = y_train[tr_idx], y_train[val_idx]

    model = RandomForestClassifier(**rf_params)
    model.fit(X_tr, y_tr)

    val_prob = model.predict_proba(X_val)[:, 1]
    rf_oof[val_idx] = val_prob
    rf_test += model.predict_proba(X_test)[:, 1] / 5

    auc = roc_auc_score(y_val, val_prob)
    rf_aucs.append(auc)
    print(f'  RF Fold {fold}  AUC = {auc:.5f}')

rf_oof_auc = roc_auc_score(y_train, rf_oof)
print(f'\nRF OOF AUC     : {rf_oof_auc:.5f}')
print(f'RF Mean CV AUC : {np.mean(rf_aucs):.5f} +/- {np.std(rf_aucs):.5f}')

print('\n-- Extra Trees 5-Fold CV (more randomness) --------------------------')
et_oof   = np.zeros(len(X_train))
et_test  = np.zeros(len(X_test))
et_aucs  = []

for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
    y_tr, y_val = y_train[tr_idx], y_train[val_idx]

    model = ExtraTreesClassifier(**et_params)
    model.fit(X_tr, y_tr)

    val_prob = model.predict_proba(X_val)[:, 1]
    et_oof[val_idx] = val_prob
    et_test += model.predict_proba(X_test)[:, 1] / 5

    auc = roc_auc_score(y_val, val_prob)
    et_aucs.append(auc)
    print(f'  ET Fold {fold}  AUC = {auc:.5f}')

et_oof_auc = roc_auc_score(y_train, et_oof)
print(f'\nET OOF AUC     : {et_oof_auc:.5f}')
print(f'ET Mean CV AUC : {np.mean(et_aucs):.5f} +/- {np.std(et_aucs):.5f}')

# -- 5. Pick best tree model --------------------------------------------------
if rf_oof_auc >= et_oof_auc:
    best_name   = 'RandomForest'
    best_oof    = rf_oof
    best_test   = rf_test
    best_auc    = rf_oof_auc
    feat_import = model.feature_importances_  # from last ET fold, use RF instead
    # refit one RF for importances
    final_rf = RandomForestClassifier(**rf_params)
    final_rf.fit(X_train, y_train)
    feat_import = final_rf.feature_importances_
else:
    best_name   = 'ExtraTrees'
    best_oof    = et_oof
    best_test   = et_test
    best_auc    = et_oof_auc
    final_et = ExtraTreesClassifier(**et_params)
    final_et.fit(X_train, y_train)
    feat_import = final_et.feature_importances_

print(f'\nBest tree model: {best_name}  (OOF AUC = {best_auc:.5f})')

# -- 6. Best F1 threshold -----------------------------------------------------
thresholds  = np.arange(0.1, 0.9, 0.01)
f1_scores   = [f1_score(y_train, (best_oof >= t).astype(int)) for t in thresholds]
best_thresh = thresholds[np.argmax(f1_scores)]
print(f'Best F1 threshold : {best_thresh:.2f}')
print(f'F1 @ threshold    : {max(f1_scores):.4f}')

# -- 7. Evaluation plots ------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

RocCurveDisplay.from_predictions(y_train, best_oof, ax=axes[0])
axes[0].set_title(f'{best_name} ROC (AUC = {best_auc:.4f})')

axes[1].plot(thresholds, f1_scores, linewidth=2)
axes[1].axvline(best_thresh, color='red', linestyle='--', label=f'Best={best_thresh:.2f}')
axes[1].set_xlabel('Threshold'); axes[1].set_ylabel('F1 Score')
axes[1].set_title('F1 Score vs Threshold'); axes[1].legend()

y_pred = (best_oof >= best_thresh).astype(int)
cm = confusion_matrix(y_train, y_pred)
ConfusionMatrixDisplay(cm, display_labels=['No Pit', 'Pit']).plot(ax=axes[2], colorbar=False)
axes[2].set_title(f'Confusion Matrix (t={best_thresh:.2f})')

plt.tight_layout()
plt.savefig('rf_evaluation.png', dpi=150, bbox_inches='tight')
plt.show()
print('Saved  =>  rf_evaluation.png')

print('\n-- Classification Report -------------------------------------------')
print(classification_report(y_train, y_pred, target_names=['No Pit (0)', 'Pit (1)']))

# -- 8. Feature importance ----------------------------------------------------
importance_df = pd.DataFrame({
    'Feature': FEATURE_COLS,
    'Importance': feat_import,
}).sort_values('Importance', ascending=False).reset_index(drop=True)

fig2, ax2 = plt.subplots(figsize=(10, 9))
sns.barplot(data=importance_df.head(25), x='Importance', y='Feature', palette='viridis', ax=ax2)
ax2.set_title(f'{best_name} Feature Importance -- Top 25')
plt.tight_layout()
plt.savefig('rf_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print('Saved  =>  rf_feature_importance.png')
print(importance_df.head(20).to_string(index=False))

# -- 9. Save OOF preds for ensemble -------------------------------------------
np.save('rf_oof_preds.npy', best_oof)
np.save('rf_test_preds.npy', best_test)
np.save('et_oof_preds.npy', et_oof)
np.save('et_test_preds.npy', et_test)

# -- 10. Save per-model submissions -------------------------------------------
sub_rf = pd.DataFrame({'id': test_ids, 'PitNextLap': rf_test})
sub_rf.to_csv('submission_rf.csv', index=False)
print('\nSaved  =>  submission_rf.csv')

sub_et = pd.DataFrame({'id': test_ids, 'PitNextLap': et_test})
sub_et.to_csv('submission_et.csv', index=False)
print('Saved  =>  submission_et.csv')

# Best of the two
sub_best_tree = pd.DataFrame({'id': test_ids, 'PitNextLap': best_test})
sub_best_tree.to_csv(f'submission_{best_name.lower()}.csv', index=False)

# -- 11. Summary --------------------------------------------------------------
print('\n' + '=' * 55)
print(f'  {best_name} F1 Pit Stop Prediction -- Results')
print('=' * 55)
print(f'  Features used   : {len(FEATURE_COLS)}')
print(f'  RF OOF AUC      : {rf_oof_auc:.5f}')
print(f'  ET OOF AUC      : {et_oof_auc:.5f}')
print(f'  Best model      : {best_name}  (AUC {best_auc:.5f})')
print(f'  Best F1 thresh  : {best_thresh:.2f}')
print(f'  F1 @ threshold  : {max(f1_scores):.4f}')
print(f'  Top feature     : {importance_df.iloc[0]["Feature"]}')
print('=' * 55)
