"""
===============================================================================
STANDALONE RESERVOIR PRODUCTION INFERENCE ENGINE
===============================================================================
Module: src/inference.py (also copied to root inference.py)
Purpose: Ingest new/unseen reservoir telemetry CSV via CLI, validate schemas,
         engineer 10 physics features, load saved model & scaler artifacts,
         reconstruct absolute production forecasts, apply domain business rules,
         and export a timestamped predictions CSV.

Usage:
    python inference.py <path_to_input_csv>
Example:
    python inference.py data/raw/norne_raw.csv
===============================================================================
"""

import os
import sys
import argparse
from datetime import datetime
import pandas as pd
import numpy as np
import joblib

# Suppress noisy TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
from tensorflow.keras.models import load_model

# ==============================================================================
# CONFIGURATION & HYPERPARAMETERS
# ==============================================================================
SEQUENCE_LENGTH = 14
SHUTIN_THRESHOLD = 0.1
TARGET_WELL = 'B-3H'  # Default target well (can be changed via --well)
MODEL_PATH = 'models/best_lstm_model.keras'
SCALER_PATH = 'models/scaler.pkl'

DELTA_FEATURES = [
    'Oil_Change', 'Gas_Change', 'Water_Change', 'Pressure_Change',
    'Oil_Change_Lag1', 'Pressure_Change_Lag1', 'Oil_Change_3D_Mean',
    'Shutin_Flag', 'Oil_Velocity', 'Oil_Norm_30D'
]

REQUIRED_BASE_COLS = ['YEAR', 'MONTH', 'DAY']


def validate_and_load_artifacts(model_path=MODEL_PATH, scaler_path=SCALER_PATH):
    """
    Validates existence of and loads the saved model and scaler artifacts.
    """
    # Check current directory and parent directory fallbacks
    if not os.path.exists(model_path):
        alt_model = os.path.join('..', model_path)
        if os.path.exists(alt_model):
            model_path = alt_model
        elif os.path.exists(os.path.join('models', 'lstm_model.keras')):
            model_path = os.path.join('models', 'lstm_model.keras')
        else:
            raise FileNotFoundError(
                f"[ERROR] Model artifact not found at '{model_path}'. "
                "Please ensure you have run 'python src/train.py' first."
            )

    if not os.path.exists(scaler_path):
        alt_scaler = os.path.join('..', scaler_path)
        if os.path.exists(alt_scaler):
            scaler_path = alt_scaler
        else:
            raise FileNotFoundError(
                f"[ERROR] Scaler artifact not found at '{scaler_path}'. "
                "Please ensure you have run 'python src/train.py' first."
            )

    print(f"[OK] Loading model from:  {model_path}")
    model = load_model(model_path)

    print(f"[OK] Loading scaler from: {scaler_path}")
    scaler = joblib.load(scaler_path)

    return model, scaler


def validate_input_csv(df, target_well=TARGET_WELL):
    """
    Validates that required time and well sensor columns exist in the input CSV.
    """
    print(f"\n[1/5] Validating Input Schema for Target Well: '{target_well}'...")

    # Check date components
    has_ymd = all(col in df.columns for col in REQUIRED_BASE_COLS)
    has_date = 'Date' in df.columns or 'DATE' in df.columns
    if not (has_ymd or has_date):
        raise ValueError(
            f"[ERROR] Missing date columns! Input CSV must contain either {REQUIRED_BASE_COLS} or 'Date'."
        )

    # Check well sensor columns
    expected_well_cols = [
        f"WOPR:{target_well}",
        f"WGPR:{target_well}",
        f"WWPR:{target_well}",
        f"WBHP:{target_well}"
    ]

    missing_cols = [col for col in expected_well_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"[ERROR] Schema validation failed for well '{target_well}'! "
            f"Missing required columns: {missing_cols}\n"
            f"Available well columns in file: {[c for c in df.columns if c.startswith('WOPR:')]}"
        )

    print(f"  [OK] All required columns found: {expected_well_cols}")
    return True


def preprocess_telemetry(df, target_well=TARGET_WELL):
    """
    Parses timestamps, sorts chronologically, removes duplicates, and restructures data.
    """
    print(f"[2/5] Parsing Timestamps & Checking Duplicates...")

    # Assemble datetime
    if all(col in df.columns for col in REQUIRED_BASE_COLS):
        df['Date'] = pd.to_datetime(df[['YEAR', 'MONTH', 'DAY']])
    elif 'DATE' in df.columns:
        df['Date'] = pd.to_datetime(df['DATE'])
    else:
        df['Date'] = pd.to_datetime(df['Date'])

    initial_len = len(df)

    # Sort chronologically
    df = df.sort_values('Date').reset_index(drop=True)

    # Check and drop duplicate timestamps
    dup_count = df.duplicated(subset=['Date']).sum()
    if dup_count > 0:
        print(f"  [WARN] Detected {dup_count} duplicate timestamp(s). Dropping duplicates (keeping last)...")
        df = df.drop_duplicates(subset=['Date'], keep='last').reset_index(drop=True)
        print(f"  [OK] Retained {len(df)} unique time records (dropped {initial_len - len(df)} duplicates).")
    else:
        print("  [OK] Zero duplicate timestamps detected.")

    # Build well dataframe
    well_df = pd.DataFrame({
        'Date': df['Date'],
        'Well_ID': target_well,
        'Oil_Rate': df[f'WOPR:{target_well}'].clip(lower=0.0),
        'Gas_Rate': df[f'WGPR:{target_well}'].clip(lower=0.0),
        'Water_Rate': df[f'WWPR:{target_well}'].clip(lower=0.0),
        'Pressure': df[f'WBHP:{target_well}'].interpolate(method='linear').bfill().ffill()
    }).set_index('Date')

    return well_df


def engineer_physics_features(well_df):
    """
    Engineers the exact 10 physics features used during training.
    """
    print(f"[3/5] Engineering 10 Physics-Informed Features...")
    df = well_df.copy()

    df['Oil_Change'] = df['Oil_Rate'].diff()
    df['Gas_Change'] = df['Gas_Rate'].diff()
    df['Water_Change'] = df['Water_Rate'].diff()
    df['Pressure_Change'] = df['Pressure'].diff()
    df['Oil_Change_Lag1'] = df['Oil_Change'].shift(1)
    df['Pressure_Change_Lag1'] = df['Pressure_Change'].shift(1)
    df['Oil_Change_3D_Mean'] = df['Oil_Change'].rolling(3).mean()

    df['Shutin_Flag'] = ((df['Oil_Rate'].diff() / (df['Oil_Rate'].shift(1).abs() + 1e-5)) < -0.40).astype(float)
    df['Oil_Velocity'] = df['Oil_Change'].diff()
    df['Oil_Norm_30D'] = df['Oil_Rate'] / (df['Oil_Rate'].rolling(30).max() + 1e-5)

    # Drop NaNs created by rolling and differencing operations
    valid_df = df.dropna().copy()
    print(f"  [OK] Feature engineering complete: {len(valid_df)} valid timesteps ready for sequence building.")

    if len(valid_df) < SEQUENCE_LENGTH:
        raise ValueError(
            f"[ERROR] Insufficient data points after feature engineering! "
            f"Need at least {SEQUENCE_LENGTH} continuous valid timesteps, but got {len(valid_df)}."
        )

    return valid_df


def run_inference(valid_df, model, scaler, seq_length=SEQUENCE_LENGTH, shutin_threshold=SHUTIN_THRESHOLD):
    """
    Builds 14-step sequences, scales features, runs predictions, and applies business rules.
    """
    print(f"[4/5] Building {seq_length}-Step Sequences & Running Model Inference...")

    # Apply scaler.transform (NOT fit)
    scaled_matrix = scaler.transform(valid_df[DELTA_FEATURES])

    X_seq, current_oil_rates, dates, well_ids = [], [], [], []

    for i in range(seq_length, len(scaled_matrix) + 1):
        X_seq.append(scaled_matrix[i - seq_length:i])
        current_oil_rates.append(valid_df['Oil_Rate'].iloc[i - 1])
        dates.append(valid_df.index[i - 1])
        well_ids.append(valid_df['Well_ID'].iloc[i - 1])

    X_seq = np.array(X_seq)
    current_oil_rates = np.array(current_oil_rates)

    # Model prediction (Delta)
    predicted_deltas = model.predict(X_seq, verbose=0).flatten()

    # Reconstruct absolute production rate: Oil_Rate + predicted_delta
    reconstructed_forecast = current_oil_rates + predicted_deltas

    # Apply Business Rules:
    # Rule 1: Non-negative physical constraint
    reconstructed_forecast = np.clip(reconstructed_forecast, a_min=0.0, a_max=None)

    # Rule 2: Force 0 if current Oil_Rate <= SHUTIN_THRESHOLD
    final_forecasts = []
    confidence_notes = []

    for curr_rate, raw_fc in zip(current_oil_rates, reconstructed_forecast):
        if curr_rate <= shutin_threshold:
            final_forecasts.append(0.0)
            confidence_notes.append("Shut-in Override")
        elif curr_rate < 50.0:
            final_forecasts.append(round(raw_fc, 2))
            confidence_notes.append("Low-Rate Warning")
        else:
            final_forecasts.append(round(raw_fc, 2))
            confidence_notes.append("Normal")

    # Build Output DataFrame
    predictions_df = pd.DataFrame({
        'Date': dates,
        'Well_ID': well_ids,
        'Current_Oil_Rate': np.round(current_oil_rates, 2),
        'Forecasted_Oil_Tomorrow': final_forecasts,
        'Confidence_Note': confidence_notes
    })

    return predictions_df


def main():
    parser = argparse.ArgumentParser(
        description="Standalone Reservoir Production Inference Engine (Norne Field AI Proxy Model)"
    )
    parser.add_argument(
        "input_csv",
        type=str,
        help="Path to the input CSV file containing raw well telemetry"
    )
    parser.add_argument(
        "--well",
        type=str,
        default=TARGET_WELL,
        help=f"Target Well ID to forecast (Default: {TARGET_WELL})"
    )

    args = parser.parse_args()

    print("=" * 80)
    print("NORNE FIELD AI PROXY MODEL — PRODUCTION INFERENCE PIPELINE")
    print("=" * 80)

    # 1. Check file path
    if not os.path.exists(args.input_csv):
        print(f"[ERROR] ERROR: Input CSV file not found: '{args.input_csv}'")
        sys.exit(1)

    try:
        # 2. Load Artifacts
        model, scaler = validate_and_load_artifacts()

        # 3. Read Raw CSV
        print(f"[OK] Reading input file: {args.input_csv}")
        raw_df = pd.read_csv(args.input_csv)

        # 4. Validate Schema
        validate_input_csv(raw_df, target_well=args.well)

        # 5. Preprocess Telemetry
        well_df = preprocess_telemetry(raw_df, target_well=args.well)

        # 6. Feature Engineering
        valid_features_df = engineer_physics_features(well_df)

        # 7. Run Inference & Apply Business Rules
        predictions_df = run_inference(
            valid_features_df,
            model=model,
            scaler=scaler,
            seq_length=SEQUENCE_LENGTH,
            shutin_threshold=SHUTIN_THRESHOLD
        )

        # 8. Export Timestamped CSV
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"predictions_{timestamp_str}.csv"
        
        # Save in current directory or data/predictions if available
        if os.path.exists("data/predictions"):
            output_filepath = os.path.join("data/predictions", output_filename)
        else:
            output_filepath = output_filename

        predictions_df.to_csv(output_filepath, index=False)

        # 9. Print Prediction Summary
        print("\n" + "=" * 80)
        print(f"PREDICTION SUMMARY — WELL: {args.well}")
        print("=" * 80)
        print(f"• Total Forecasted Steps:   {len(predictions_df)}")
        print(f"• Date Range:                {predictions_df['Date'].min().strftime('%Y-%m-%d')} to {predictions_df['Date'].max().strftime('%Y-%m-%d')}")
        print(f"• Average Forecasted Rate:   {predictions_df['Forecasted_Oil_Tomorrow'].mean():.2f} sm3/day")
        print(f"• Max Forecasted Rate:       {predictions_df['Forecasted_Oil_Tomorrow'].max():.2f} sm3/day")
        print(f"• Shut-in Overrides Applied: {(predictions_df['Confidence_Note'] == 'Shut-in Override').sum()} steps")
        print(f"• Low-Rate Warnings:         {(predictions_df['Confidence_Note'] == 'Low-Rate Warning').sum()} steps")
        print(f"• Output Saved To:           {output_filepath}")
        print("=" * 80)
        print("\nFirst 5 Predictions:")
        print(predictions_df.head().to_string(index=False))
        print("\nLast 5 Predictions:")
        print(predictions_df.tail().to_string(index=False))
        print("\n[SUCCESS] Standalone inference completed successfully!")

    except Exception as e:
        print(f"\n[ERROR] INFERENCE FAILED: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
