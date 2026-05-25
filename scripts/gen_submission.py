import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf
import warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

WINDOW = 10
NUMERIC_FEATURES = [
    'LapNumber', 'Stint', 'TyreLife', 'Position',
    'LapTime (s)', 'LapTime_Delta', 'Cumulative_Degradation',
    'RaceProgress', 'Position_Change', 'PitStop'
]
FEATURE_COLS = NUMERIC_FEATURES + ['Compound_enc']

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
train = pd.read_csv('Data/train.csv')
test  = pd.read_csv('Data/test.csv')
sample_sub = pd.read_csv('Data/sample_submission.csv')

# ── Encode + scale (same transforms as training) ──────────────────────────────
le = LabelEncoder()
all_compounds = pd.concat([train['Compound'], test['Compound']]).fillna('UNKNOWN')
le.fit(all_compounds)
train['Compound_enc'] = le.transform(train['Compound'].fillna('UNKNOWN'))
test['Compound_enc']  = le.transform(test['Compound'].fillna('UNKNOWN'))

train[FEATURE_COLS] = train[FEATURE_COLS].fillna(0)
test[FEATURE_COLS]  = test[FEATURE_COLS].fillna(0)

scaler = StandardScaler()
train[FEATURE_COLS] = scaler.fit_transform(train[FEATURE_COLS])
test[FEATURE_COLS]  = scaler.transform(test[FEATURE_COLS])

# ── Build test sequences using combined session history ───────────────────────
print("Building test sequences from combined train+test history...")
meta_cols  = ['Year', 'Race', 'Driver', 'LapNumber', 'id']
train_hist = train[meta_cols + FEATURE_COLS].copy()
test_hist  = test[meta_cols + FEATURE_COLS].copy()
# Drop duplicate LapNumber that comes from FEATURE_COLS
train_hist = train_hist.loc[:, ~train_hist.columns.duplicated()]
test_hist  = test_hist.loc[:, ~test_hist.columns.duplicated()]
all_data   = pd.concat([train_hist, test_hist], ignore_index=True)
all_data   = all_data.sort_values(['Year', 'Race', 'Driver', 'LapNumber'])

test_id_set = set(test['id'].values)

def build_test_sequences(all_df, test_ids, feature_cols, window):
    X_list, id_list = [], []
    for _, grp in all_df.groupby(['Year', 'Race', 'Driver'], sort=False):
        feats = grp[feature_cols].values
        ids   = grp['id'].values
        n     = len(feats)
        for i in range(window, n):
            if ids[i] in test_ids:
                X_list.append(feats[i - window: i])
                id_list.append(ids[i])
    return np.array(X_list, dtype=np.float32), np.array(id_list)

X_test, test_seq_ids = build_test_sequences(all_data, test_id_set, FEATURE_COLS, WINDOW)
print(f"  Sequences built: {X_test.shape}  ({len(test_seq_ids)/len(test)*100:.1f}% of test rows)")

# ── Load trained model and predict ───────────────────────────────────────────
print("Loading model...")
model = tf.keras.models.load_model('bilstm_pitstop.keras')

test_probs = model.predict(X_test, batch_size=512, verbose=1).ravel()

id_to_prob = dict(zip(test_seq_ids, test_probs))
fallback   = float(np.median(test_probs))
print(f"Fallback (median) probability for uncovered rows: {fallback:.4f}")

# ── Build submission ──────────────────────────────────────────────────────────
submission = sample_sub.copy()
submission['PitNextLap'] = submission['id'].map(id_to_prob).fillna(fallback)

covered = submission['id'].isin(id_to_prob).sum()
print(f"\nCoverage: {covered}/{len(submission)} rows ({covered/len(submission)*100:.1f}%)")
print(submission['PitNextLap'].describe())

submission.to_csv('submission_bilstm.csv', index=False)
print("\nSaved: submission_bilstm.csv")
print(submission.head(10).to_string())
