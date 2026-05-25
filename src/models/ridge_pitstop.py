"""
F1 Pit Stop Prediction -- Ridge Regression (Linear Probability Model)
Treats the binary target (0/1) as a continuous variable and uses L2-regularized
linear regression. Outputs are clipped to [0,1] to serve as probability estimates.
Fundamentally different from logistic regression — no sigmoid, direct OLS loss.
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

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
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
ALPHA    = 1.0   # L2 regularisation strength

# -- 1. Load engineered features -----------------------------------------------
print('Loading engineered features...')
train_fe = pd.read_parquet(DATA_DIR / 'train_fe.parquet')
test_fe  = pd.read_parquet(DATA_DIR / 'test_fe.parquet')
print(f'train_fe : {train_fe.shape}   test_fe : {test_fe.shape}')

# -- 2. Feature matrix ---------------------------------------------------------
DROP_COLS    = ['id', TARGET, 'Driver', 'Compound', 'Race']
FEATURE_COLS = [c for c in train_fe.columns if c not in DROP_COLS]

X_train  = train_fe[FEATURE_COLS].fillna(0).values.astype(np.float32)
y_train  = train_fe[TARGET].astype(float).values   # float target for regression
X_test   = test_fe[FEATURE_COLS].fillna(0).values.astype(np.float32)
test_ids = test_fe['id'].values

print(f'Features : {len(FEATURE_COLS)}')
pos_rate = y_train.mean()
print(f'Class balance: 0={1-pos_rate:.3f}  1={pos_rate:.3f}')

# -- 3. Model: Ridge regression pipeline ---------------------------------------
ridge_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('ridge', Ridge(alpha=ALPHA, fit_intercept=True)),
])

# -- 4. 5-Fold Stratified CV ---------------------------------------------------
cv         = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_preds  = np.zeros(len(X_train))
test_preds = np.zeros(len(X_test))
fold_aucs  = []

y_strat = (y_train > 0.5).astype(int)   # integer labels for stratification

print('\n-- Ridge Regression 5-Fold CV ----------------------------------------')
for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_strat), 1):
    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
    y_tr, y_val = y_train[tr_idx], y_train[val_idx]

    ridge_pipe.fit(X_tr, y_tr)

    val_pred = ridge_pipe.predict(X_val)
    val_pred = np.clip(val_pred, 0.0, 1.0)
    oof_preds[val_idx] = val_pred

    test_pred = np.clip(ridge_pipe.predict(X_test), 0.0, 1.0)
    test_preds += test_pred / 5

    auc = roc_auc_score(y_strat[val_idx], val_pred)
    fold_aucs.append(auc)
    print(f'  Fold {fold}  AUC = {auc:.5f}')

oof_auc = roc_auc_score(y_strat, oof_preds)
print(f'\nOOF AUC     : {oof_auc:.5f}')
print(f'Mean CV AUC : {np.mean(fold_aucs):.5f} +/- {np.std(fold_aucs):.5f}')
print(f'Test preds  : min={test_preds.min():.4f}  max={test_preds.max():.4f}  mean={test_preds.mean():.4f}')

# -- 5. Best F1 threshold ------------------------------------------------------
thresholds  = np.arange(0.1, 0.9, 0.01)
f1_scores   = [f1_score(y_strat, (oof_preds >= t).astype(int)) for t in thresholds]
best_thresh = thresholds[np.argmax(f1_scores)]
print(f'Best F1 threshold : {best_thresh:.2f}')
print(f'F1 @ threshold    : {max(f1_scores):.4f}')

# -- 6. Evaluation plots -------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

RocCurveDisplay.from_predictions(y_strat, oof_preds, ax=axes[0])
axes[0].set_title(f'Ridge Regression ROC (AUC = {oof_auc:.4f})')

axes[1].plot(thresholds, f1_scores, linewidth=2)
axes[1].axvline(best_thresh, color='red', linestyle='--', label=f'Best={best_thresh:.2f}')
axes[1].set_xlabel('Threshold')
axes[1].set_ylabel('F1 Score')
axes[1].set_title('F1 Score vs Threshold')
axes[1].legend()

y_pred = (oof_preds >= best_thresh).astype(int)
cm = confusion_matrix(y_strat, y_pred)
ConfusionMatrixDisplay(cm, display_labels=['No Pit', 'Pit']).plot(ax=axes[2], colorbar=False)
axes[2].set_title(f'Confusion Matrix (t={best_thresh:.2f})')

plt.tight_layout()
plt.savefig('ridge_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved  =>  ridge_evaluation.png')

print('\n-- Classification Report -------------------------------------------')
print(classification_report(y_strat, y_pred, target_names=['No Pit (0)', 'Pit (1)']))

# -- 7. Top feature coefficients (after scaling) -------------------------------
ridge_model = ridge_pipe.named_steps['ridge']
coef_       = ridge_model.coef_
coef_df = pd.DataFrame({
    'Feature':    FEATURE_COLS,
    'Coefficient': coef_,
    'Abs_Coef':   np.abs(coef_),
}).sort_values('Abs_Coef', ascending=False).reset_index(drop=True)

fig2, ax2 = plt.subplots(figsize=(10, 9))
top25  = coef_df.head(25).copy()
colors = ['steelblue' if c > 0 else 'coral' for c in top25['Coefficient']]
ax2.barh(top25['Feature'], top25['Coefficient'], color=colors)
ax2.set_title('Ridge Regression Coefficients -- Top 25 by |coef|')
ax2.axvline(0, color='black', linewidth=0.8)
plt.tight_layout()
plt.savefig('ridge_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved  =>  ridge_feature_importance.png')
print(coef_df.head(20).to_string(index=False))

# -- 8. Save OOF predictions for ensemble -------------------------------------
np.save('ridge_oof_preds.npy', oof_preds)
np.save('ridge_test_preds.npy', test_preds)

# -- 9. Submission -------------------------------------------------------------
sub = pd.DataFrame({'id': test_ids, 'PitNextLap': test_preds})
sub.to_csv('submission_ridge.csv', index=False)
print('\nSaved  =>  submission_ridge.csv')

# -- 10. Summary ---------------------------------------------------------------
print('\n' + '=' * 55)
print('  Ridge Regression F1 Pit Stop -- Results')
print('=' * 55)
print(f'  Features used   : {len(FEATURE_COLS)}')
print(f'  Alpha (L2)      : {ALPHA}')
print(f'  OOF ROC-AUC     : {oof_auc:.5f}')
print(f'  Mean CV AUC     : {np.mean(fold_aucs):.5f} +/- {np.std(fold_aucs):.5f}')
print(f'  Best F1 thresh  : {best_thresh:.2f}')
print(f'  F1 @ threshold  : {max(f1_scores):.4f}')
print(f'  Top feature     : {coef_df.iloc[0]["Feature"]}')
print(f'  Submission file : submission_ridge.csv')
print('=' * 55)
