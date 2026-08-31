import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data Paths
RAW_DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'norne_raw.csv')
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'norne_features_ready.csv')

# Model Paths
RIDGE_SAVE_PATH = os.path.join(BASE_DIR, 'models', 'ridge_model.pkl')
GRU_SAVE_PATH = os.path.join(BASE_DIR, 'models', 'gru_model.keras')
LSTM_SAVE_PATH = os.path.join(BASE_DIR, 'models', 'lstm_model.keras')
SCALER_SAVE_PATH = os.path.join(BASE_DIR, 'models', 'scaler.pkl')

# Model Hyperparameters
SEQUENCE_LENGTH = 14
RANDOM_SEED = 42
