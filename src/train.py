import os
import random
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import config

def set_deterministic_seed(seed=42):
    """Strict deterministic seed locking across OS, Python, NumPy, and TensorFlow."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.keras.utils.set_random_seed(seed)
    except AttributeError:
        pass

def build_sequences(group_df, feature_cols, scaler):
    scaled = scaler.transform(group_df[feature_cols])
    X_seq, y_seq = [], []
    for i in range(config.SEQUENCE_LENGTH, len(scaled)):
        X_seq.append(scaled[i - config.SEQUENCE_LENGTH:i])
        y_seq.append(group_df['Target_Delta'].iloc[i])
    return np.array(X_seq), np.array(y_seq)

def main():
    print("==================================================")
    print("STARTING AUTOMATED MULTI-MODEL TRAINING PIPELINE")
    print("==================================================")
    set_deterministic_seed(config.RANDOM_SEED)
    os.makedirs(os.path.dirname(config.RIDGE_SAVE_PATH), exist_ok=True)
    
    if not os.path.exists(config.PROCESSED_DATA_PATH):
        print(f"[ERROR] ERROR: Processed data not found at '{config.PROCESSED_DATA_PATH}'. Run build_features.py first.")
        return

    df_multi = pd.read_csv(config.PROCESSED_DATA_PATH, index_col='Date')
    
    delta_features = [
        'Oil_Change', 'Gas_Change', 'Water_Change', 'Pressure_Change',
        'Oil_Change_Lag1', 'Pressure_Change_Lag1', 'Oil_Change_3D_Mean',
        'Shutin_Flag', 'Oil_Velocity', 'Oil_Norm_30D'
    ]

    # Fit Scaler on 70% Train Split only
    scaler = StandardScaler()
    train_dfs = []
    for well, group in df_multi.groupby('Well_ID'):
        train_size = int(len(group) * 0.70)
        train_dfs.append(group.iloc[:train_size])
    
    scaler.fit(pd.concat(train_dfs)[delta_features])
    joblib.dump(scaler, config.SCALER_SAVE_PATH)
    print(f"[OK] Scaler fitted on 70% train split and saved to: {config.SCALER_SAVE_PATH}")

    # Build Training & Validation Sets
    X_train_list, y_train_list = [], []
    X_val_list, y_val_list = [], []

    for well, group in df_multi.groupby('Well_ID'):
        n = len(group)
        train_size = int(n * 0.70)
        val_size = int(n * 0.15)
        
        train_g = group.iloc[:train_size]
        val_g = group.iloc[train_size:train_size+val_size]
        
        if len(train_g) >= config.SEQUENCE_LENGTH:
            Xt, yt = build_sequences(train_g, delta_features, scaler)
            if len(Xt) > 0:
                X_train_list.append(Xt)
                y_train_list.append(yt)
                
        if len(val_g) >= config.SEQUENCE_LENGTH:
            Xv, yv = build_sequences(val_g, delta_features, scaler)
            if len(Xv) > 0:
                X_val_list.append(Xv)
                y_val_list.append(yv)

    X_train = np.concatenate(X_train_list)
    y_train = np.concatenate(y_train_list)
    X_val = np.concatenate(X_val_list)
    y_val = np.concatenate(y_val_list)

    print(f"[OK] Train Tensors: X={X_train.shape}, y={y_train.shape}")
    print(f"[OK] Val Tensors:   X={X_val.shape}, y={y_val.shape}")

    # 1. Train Ridge Regression Baseline
    print("\n[1/3] Training Ridge Regression Baseline...")
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_flat, y_train)
    joblib.dump(ridge, config.RIDGE_SAVE_PATH)
    print(f"[OK] Ridge model saved to: {config.RIDGE_SAVE_PATH}")

    early_stop = EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True)

    # 2. Train Seq2Seq GRU Model (Reset Seed before model)
    set_deterministic_seed(config.RANDOM_SEED)
    print("\n[2/3] Training Seq2Seq GRU Model...")
    gru = Sequential([
        GRU(64, activation='tanh', input_shape=(config.SEQUENCE_LENGTH, len(delta_features))),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    gru.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.003), loss='mse')
    gru.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=35, batch_size=32, verbose=0, callbacks=[early_stop])
    gru.save(config.GRU_SAVE_PATH)
    print(f"[OK] GRU model saved to: {config.GRU_SAVE_PATH}")

    # 3. Train Seq2Seq Stacked LSTM Model (Reset Seed directly before model)
    set_deterministic_seed(config.RANDOM_SEED)
    print("\n[3/3] Training Seq2Seq Stacked LSTM Model...")
    lstm = Sequential([
        LSTM(64, activation='tanh', input_shape=(config.SEQUENCE_LENGTH, len(delta_features)), return_sequences=True),
        Dropout(0.2),
        LSTM(32, activation='tanh'),
        Dropout(0.1),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    lstm.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.003), loss='mse')
    lstm.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=35, batch_size=32, verbose=0, callbacks=[early_stop])
    lstm.save(config.LSTM_SAVE_PATH)
    
    # Also save to best_lstm_model.keras for inference.py
    best_path = os.path.join(os.path.dirname(config.LSTM_SAVE_PATH), 'best_lstm_model.keras')
    lstm.save(best_path)
    print(f"[OK] Stacked LSTM model saved to: {config.LSTM_SAVE_PATH} and {best_path}")

    print("\n[SUCCESS] Multi-Model Training Complete! All artifacts saved to /models.")

if __name__ == "__main__":
    main()
