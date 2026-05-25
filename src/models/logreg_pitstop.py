"""
F1 Pit Stop Prediction -- Logistic Regression
A linear model -- fundamentally different from all tree-based approaches.
With 40+ engineered features (polynomial terms, interactions, encodings),
logistic regression can model complex patterns without trees.

Fast: ~30-60 seconds on 439K rows x 50 features.
"""
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')   # non-interactive backend — no display needed

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.linear_model import LogisticRegression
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

# -- 1. Load engineered features ----------------------------------------------
print('Loading engineered features...')
train_fe = pd.read_parquet(DATA_DIR / 'train_fe.parquet')
test_fe  = pd.read_parquet(DATA_DIR / 'test_fe.parquet')
print(f'train_fe : {train_fe.shape}   test_fe : {test_fe.shape}')

# -- 2. Feature matrix --------------------------------------------------------
DROP_COLS    = ['id', TARGET, 'Driver', 'Compound', 'Race']
FEATURE_COLS = [c for c in train_fe.columns if c not in DROP_COLS]

X_train  = train_fe[FEATURE_COLS].fillna(0).values.astype(np.float32)
y_train  = train_fe[TARGET].astype(int).values
X_test   = test_fe[FEATURE_COLS].fillna(0).values.astype(np.float32)
test_ids = test_fe['id'].values

print(f'Features : {len(FEATURE_COLS)}')
print(f'Class balance: 0={np.mean(y_train==0):.3f}  1={np.mean(y_train==1):.3f}')

neg = np.sum(y_train == 0)
pos = np.sum(y_train == 1)
print(f'Class weight (neg/pos) ratio: {neg/pos:.3f}')

# -- 3. Model: L2-regularized logistic regression ----------------------------
# class_weight='balanced' up-weights the minority class (pit=1) automatically.
# solver='saga' supports large datasets efficiently.
lr_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('lr', LogisticRegression(
        C             = 1.0,
        penalty       = 'l2',
        solver        = 'lbfgs',     # Newton-like, ~20-50 iterations typical
        class_weight  = 'balanced',
        max_iter      = 300,
        random_state  = SEED,
        n_jobs        = 1,           # lbfgs is sequential
        tol           = 1e-3,        # looser tol for speed
        warm_start    = False,
    ))
])

# -- 4. 5-Fold Stratified CV --------------------------------------------------
cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_preds = np.zeros(len(X_train))
test_preds = np.zeros(len(X_test))
fold_aucs  = []

print('\n-- Logistic Regression 5-Fold CV ------------------------------------')
for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
    y_tr, y_val = y_train[tr_idx], y_train[val_idx]

    lr_pipe.fit(X_tr, y_tr)

    val_prob = lr_pipe.predict_proba(X_val)[:, 1]
    oof_preds[val_idx] = val_prob
    test_preds += lr_pipe.predict_proba(X_test)[:, 1] / 5

    auc = roc_auc_score(y_val, val_prob)
    fold_aucs.append(auc)
    print(f'  Fold {fold}  AUC = {auc:.5f}')

oof_auc = roc_auc_score(y_train, oof_preds)
print(f'\nOOF AUC     : {oof_auc:.5f}')
print(f'Mean CV AUC : {np.mean(fold_aucs):.5f} +/- {np.std(fold_aucs):.5f}')

# -- 5. Best F1 threshold -----------------------------------------------------
thresholds  = np.arange(0.1, 0.9, 0.01)
f1_scores   = [f1_score(y_train, (oof_preds >= t).astype(int)) for t in thresholds]
best_thresh = thresholds[np.argmax(f1_scores)]
print(f'Best F1 threshold : {best_thresh:.2f}')
print(f'F1 @ threshold    : {max(f1_scores):.4f}')

# -- 6. Evaluation plots ------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

RocCurveDisplay.from_predictions(y_train, oof_preds, ax=axes[0])
axes[0].set_title(f'Logistic Regression ROC (AUC = {oof_auc:.4f})')

axes[1].plot(thresholds, f1_scores, linewidth=2)
axes[1].axvline(best_thresh, color='red', linestyle='--', label=f'Best={best_thresh:.2f}')
axes[1].set_xlabel('Threshold'); axes[1].set_ylabel('F1 Score')
axes[1].set_title('F1 Score vs Threshold'); axes[1].legend()

y_pred = (oof_preds >= best_thresh).astype(int)
cm = confusion_matrix(y_train, y_pred)
ConfusionMatrixDisplay(cm, display_labels=['No Pit', 'Pit']).plot(ax=axes[2], colorbar=False)
axes[2].set_title(f'Confusion Matrix (t={best_thresh:.2f})')

plt.tight_layout()
plt.savefig('logreg_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved  =>  logreg_evaluation.png')

print('\n-- Classification Report -------------------------------------------')
print(classification_report(y_train, y_pred, target_names=['No Pit (0)', 'Pit (1)']))

# -- 7. Top feature coefficients (after scaling) ------------------------------
scaler_     = lr_pipe.named_steps['scaler']
lr_model    = lr_pipe.named_steps['lr']
coef_       = lr_model.coef_[0]
coef_df = pd.DataFrame({
    'Feature': FEATURE_COLS,
    'Coefficient': coef_,
    'Abs_Coef': np.abs(coef_),
}).sort_values('Abs_Coef', ascending=False).reset_index(drop=True)

fig2, ax2 = plt.subplots(figsize=(10, 9))
top25 = coef_df.head(25).copy()
colors = ['steelblue' if c > 0 else 'coral' for c in top25['Coefficient']]
ax2.barh(top25['Feature'], top25['Coefficient'], color=colors)
ax2.set_title('Logistic Regression Coefficients -- Top 25 by |coef|')
ax2.axvline(0, color='black', linewidth=0.8)
plt.tight_layout()
plt.savefig('logreg_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved  =>  logreg_feature_importance.png')
print(coef_df.head(20).to_string(index=False))

# -- 8. Save OOF predictions for ensemble ------------------------------------
np.save('logreg_oof_preds.npy', oof_preds)
np.save('logreg_test_preds.npy', test_preds)

# -- 9. Submission ------------------------------------------------------------
sub = pd.DataFrame({'id': test_ids, 'PitNextLap': test_preds})
sub.to_csv('submission_logreg.csv', index=False)
print('\nSaved  =>  submission_logreg.csv')

# -- 10. Summary --------------------------------------------------------------
print('\n' + '=' * 55)
print('  Logistic Regression F1 Pit Stop -- Results')
print('=' * 55)
print(f'  Features used   : {len(FEATURE_COLS)}')
print(f'  OOF ROC-AUC     : {oof_auc:.5f}')
print(f'  Mean CV AUC     : {np.mean(fold_aucs):.5f} +/- {np.std(fold_aucs):.5f}')
print(f'  Best F1 thresh  : {best_thresh:.2f}')
print(f'  F1 @ threshold  : {max(f1_scores):.4f}')
print(f'  Top feature     : {coef_df.iloc[0]["Feature"]}')
print(f'  Submission file : submission_logreg.csv')
print('=' * 55)
