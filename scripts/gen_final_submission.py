"""
Generate final submission by ensembling all available model predictions.

Uses AUC-weighted blending with power-scaling (p=3) to up-weight stronger models:
  - LightGBM          (OOF AUC ~0.942  -- engineered features, primary)
  - Logistic Regression (OOF AUC ~0.873 -- linear model, different family)
  - XGBoost           (OOF AUC ~0.875  -- raw features, optional)

Run order:
  1. lgbm_pitstop.ipynb        => submission_lgbm.csv
  2. logreg_pitstop.py         => submission_logreg.csv
  3. xgboost_pitstop.ipynb     => submission_xgboost.csv  (optional)
  4. python gen_final_submission.py
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

DATA_DIR = Path('Data')

def load_sub(path):
    df = pd.read_csv(path).sort_values('id').reset_index(drop=True)
    return df.set_index('id')['PitNextLap']

predictions = {}
known_auc   = {}

LGBM_AUC    = 0.942
LOGREG_AUC  = 0.87297
XGBOOST_AUC = 0.875

train_fe = None  # lazy-load once

def get_train_fe():
    global train_fe
    if train_fe is None:
        train_fe = pd.read_parquet(DATA_DIR / 'train_fe.parquet')
    return train_fe

def auto_auc(oof_path):
    oof = np.load(str(oof_path))
    return roc_auc_score(get_train_fe()['PitNextLap'].astype(int), oof)

# LightGBM (required)
lgbm_path = Path('submission_lgbm.csv')
if lgbm_path.exists():
    predictions['lgbm'] = load_sub(lgbm_path)
    known_auc['lgbm']   = LGBM_AUC
    print(f'Loaded LightGBM        : {lgbm_path}  (AUC {LGBM_AUC:.4f})')
else:
    print(f'WARNING: {lgbm_path} not found -- run lgbm_pitstop.ipynb first.')

# Logistic Regression
logreg_path = Path('submission_logreg.csv')
if logreg_path.exists():
    predictions['logreg'] = load_sub(logreg_path)
    lr_oof = Path('logreg_oof_preds.npy')
    auc = auto_auc(lr_oof) if lr_oof.exists() else LOGREG_AUC
    known_auc['logreg'] = auc
    print(f'Loaded LogisticRegr    : {logreg_path}  (AUC {auc:.4f})')
else:
    print(f'LogReg not found -- run logreg_pitstop.py')

# XGBoost (optional)
xgb_path = Path('submission_xgboost.csv')
if xgb_path.exists():
    predictions['xgboost'] = load_sub(xgb_path)
    known_auc['xgboost']   = XGBOOST_AUC
    print(f'Loaded XGBoost         : {xgb_path}  (AUC {XGBOOST_AUC:.4f})')
else:
    print(f'XGBoost not found      -- skipping (optional).')

if not predictions:
    raise RuntimeError('No prediction files found. Run at least lgbm_pitstop.ipynb first.')

# Power-scaled AUC weighting (p=3): strongly up-weights the best model.
# This prevents weaker models from diluting the best model's predictions.
POWER = 3
raw_w = {k: known_auc.get(k, 0.90) ** POWER for k in predictions}
total_w = sum(raw_w.values())
norm_w  = {k: v / total_w for k, v in raw_w.items()}

print('\nEnsemble weights:')
for k, w in norm_w.items():
    print(f'  {k:<14}: {w:.4f}  (AUC {known_auc[k]:.4f})')

ids     = sorted(next(iter(predictions.values())).index)
blended = pd.Series(0.0, index=ids)
for model, preds in predictions.items():
    blended += norm_w[model] * preds.reindex(ids).fillna(preds.mean())

sub      = pd.DataFrame({'id': ids, 'PitNextLap': blended.values})
out_path = 'submission_final.csv'
sub.to_csv(out_path, index=False)

print(f'\nSaved  =>  {out_path}')
print(f'Rows       : {len(sub):,}')
print(f'Pred range : [{blended.min():.4f}, {blended.max():.4f}]')
print(f'Mean pred  : {blended.mean():.4f}')
print(sub.head(10).to_string(index=False))
print('\n==== Final Submission Summary ====')
print(f'Models used : {list(predictions.keys())}')
print(f'Output file : {out_path}')
