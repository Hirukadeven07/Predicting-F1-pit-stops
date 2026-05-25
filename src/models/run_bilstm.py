import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, f1_score
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Bidirectional, LSTM, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── 1. Load ──────────────────────────────────────────────────────────────────
print("Loading data...")
train = pd.read_csv('Data/train.csv')
test  = pd.read_csv('Data/test.csv')
sample_sub = pd.read_csv('Data/sample_submission.csv')
print(f"  train={train.shape}  test={test.shape}")

# ── 2. Feature setup ─────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    'LapNumber', 'Stint', 'TyreLife', 'Position',
    'LapTime (s)', 'LapTime_Delta', 'Cumulative_Degradation',
    'RaceProgress', 'Position_Change', 'PitStop'
]
CAT_FEATURES = ['Compound']
TARGET = 'PitNextLap'
WINDOW = 10

le = LabelEncoder()
all_compounds = pd.concat([train['Compound'], test['Compound']]).fillna('UNKNOWN')
le.fit(all_compounds)
train['Compound_enc'] = le.transform(train['Compound'].fillna('UNKNOWN'))
test['Compound_enc']  = le.transform(test['Compound'].fillna('UNKNOWN'))

FEATURE_COLS = NUMERIC_FEATURES + ['Compound_enc']

train[FEATURE_COLS] = train[FEATURE_COLS].fillna(0)
test[FEATURE_COLS]  = test[FEATURE_COLS].fillna(0)

# ── 3. Scale ─────────────────────────────────────────────────────────────────
scaler = StandardScaler()
train[FEATURE_COLS] = scaler.fit_transform(train[FEATURE_COLS])
test[FEATURE_COLS]  = scaler.transform(test[FEATURE_COLS])

# ── 4. Build sequences ───────────────────────────────────────────────────────
def build_sequences(df, feature_cols, target_col=None, window=WINDOW):
    X_list, y_list, idx_list = [], [], []
    groups = df.sort_values(['Year', 'Race', 'Driver', 'LapNumber'])
    for _, grp in groups.groupby(['Year', 'Race', 'Driver'], sort=False):
        feats = grp[feature_cols].values
        n = len(feats)
        if n < window:
            continue
        for i in range(window, n):
            X_list.append(feats[i - window: i])
            if target_col is not None:
                y_list.append(grp[target_col].values[i])
            idx_list.append(grp.index[i])
    X = np.array(X_list, dtype=np.float32)
    if target_col is not None:
        return X, np.array(y_list, dtype=np.float32), np.array(idx_list)
    return X, np.array(idx_list)

print("Building train sequences...")
X_all, y_all, idx_all = build_sequences(train, FEATURE_COLS, TARGET, WINDOW)
print(f"  X_all={X_all.shape}  positive_rate={y_all.mean():.4f}")

split = int(len(X_all) * 0.8)
X_train, X_val = X_all[:split], X_all[split:]
y_train, y_val = y_all[:split], y_all[split:]
print(f"  X_train={X_train.shape}  X_val={X_val.shape}")

# ── 5. Model ─────────────────────────────────────────────────────────────────
def build_bilstm(seq_len, n_features):
    inp = Input(shape=(seq_len, n_features))
    x = Bidirectional(LSTM(128, return_sequences=True))(inp)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    x = Bidirectional(LSTM(64, return_sequences=False))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    out = Dense(1, activation='sigmoid')(x)
    model = Model(inp, out)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    return model

model = build_bilstm(WINDOW, len(FEATURE_COLS))
model.summary()

# ── 6. Train ─────────────────────────────────────────────────────────────────
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
class_weight = {0: 1.0, 1: float(pos_weight)}
print(f"\nClass weight for pit=1: {pos_weight:.2f}")

callbacks = [
    EarlyStopping(monitor='val_auc', patience=5, restore_best_weights=True, mode='max', verbose=1),
    ReduceLROnPlateau(monitor='val_auc', factor=0.5, patience=3, min_lr=1e-5, mode='max', verbose=1)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=512,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1
)

# ── 7. Evaluate ───────────────────────────────────────────────────────────────
print("\nEvaluating on validation set...")
val_probs = model.predict(X_val, batch_size=512, verbose=0).ravel()
auc = roc_auc_score(y_val, val_probs)
print(f"Val ROC-AUC: {auc:.4f}")

thresholds = np.arange(0.1, 0.9, 0.01)
f1_scores  = [f1_score(y_val, (val_probs >= t).astype(int), zero_division=0) for t in thresholds]
best_thresh = thresholds[np.argmax(f1_scores)]
print(f"Best threshold: {best_thresh:.2f}  Best F1: {max(f1_scores):.4f}")

val_preds = (val_probs >= best_thresh).astype(int)
print(classification_report(y_val, val_preds, target_names=['No Pit', 'Pit']))

# ── 8. Test predictions ───────────────────────────────────────────────────────
# Sessions are split randomly between train and test, so we need the full
# combined session history to build proper WINDOW-length lookback sequences.
print("\nBuilding test sequences from combined train+test history...")
train_hist = train[['Year', 'Race', 'Driver', 'LapNumber', 'id'] + FEATURE_COLS].copy()
test_hist  = test[['Year', 'Race', 'Driver', 'LapNumber', 'id'] + FEATURE_COLS].copy()
all_data   = pd.concat([train_hist, test_hist], ignore_index=True)
all_data   = all_data.sort_values(['Year', 'Race', 'Driver', 'LapNumber'])

test_id_set = set(test['id'].values)

def build_test_sequences_combined(all_df, test_ids, feature_cols, window=WINDOW):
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

X_test, test_seq_ids = build_test_sequences_combined(all_data, test_id_set, FEATURE_COLS, WINDOW)
print(f"  X_test={X_test.shape}")

test_probs = model.predict(X_test, batch_size=512, verbose=0).ravel()

id_to_prob = dict(zip(test_seq_ids, test_probs))
fallback   = float(np.median(test_probs))

submission = sample_sub.copy()
submission['PitNextLap'] = submission['id'].map(id_to_prob).fillna(fallback)

print(f"\nSubmission stats:")
print(submission['PitNextLap'].describe())
print(f"Coverage: {submission['id'].isin(id_to_prob).mean()*100:.1f}% ({submission['id'].isin(id_to_prob).sum()} / {len(submission)} rows)")

submission.to_csv('submission_bilstm.csv', index=False)
print("\nSaved: submission_bilstm.csv")

model.save('bilstm_pitstop.keras')
print("Saved: bilstm_pitstop.keras")
