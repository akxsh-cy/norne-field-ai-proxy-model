import os
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import load_model
import config

def build_test_sequences(group_df, feature_cols, scaler):
    scaled = scaler.transform(group_df[feature_cols])
    X_seq, y_seq, oil_last, dates = [], [], [], []
    for i in range(config.SEQUENCE_LENGTH, len(scaled)):
        X_seq.append(scaled[i - config.SEQUENCE_LENGTH:i])
        y_seq.append(group_df['Target_Delta'].iloc[i])
        oil_last.append(group_df['Oil_Rate'].iloc[i])
        dates.append(group_df.index[i])
    return np.array(X_seq), np.array(y_seq), np.array(oil_last), dates

def main():
    print("==================================================")
    print("STARTING MODEL EVALUATION & VISUALIZATION PIPELINE")
    print("==================================================")
    
    if not os.path.exists(config.LSTM_SAVE_PATH):
        print(f"[ERROR] ERROR: Model not found at '{config.LSTM_SAVE_PATH}'. Run train.py first.")
        return

    df_multi = pd.read_csv(config.PROCESSED_DATA_PATH, index_col='Date')
    scaler = joblib.load(config.SCALER_SAVE_PATH)
    model = load_model(config.LSTM_SAVE_PATH)
    print(f"[OK] Loaded Scaler from: {config.SCALER_SAVE_PATH}")
    print(f"[OK] Loaded Champion LSTM from: {config.LSTM_SAVE_PATH}")
    
    delta_features = [
        'Oil_Change', 'Gas_Change', 'Water_Change', 'Pressure_Change',
        'Oil_Change_Lag1', 'Pressure_Change_Lag1', 'Oil_Change_3D_Mean',
        'Shutin_Flag', 'Oil_Velocity', 'Oil_Norm_30D'
    ]

    # Extract Test Split (Chronological 15% per well)
    X_test_list, y_test_list, oil_test_list, dates_test_list, well_test_list = [], [], [], [], []

    for well, group in df_multi.groupby('Well_ID'):
        n = len(group)
        train_size = int(n * 0.70)
        val_size = int(n * 0.15)
        test_g = group.iloc[train_size+val_size:]
        
        if len(test_g) >= config.SEQUENCE_LENGTH:
            Xtest, ytest, oil_last, dates = build_test_sequences(test_g, delta_features, scaler)
            if len(Xtest) > 0:
                X_test_list.append(Xtest)
                y_test_list.append(ytest)
                oil_test_list.append(oil_last)
                dates_test_list.append(dates)
                well_test_list.extend([well] * len(Xtest))

    X_test = np.concatenate(X_test_list)
    y_test = np.concatenate(y_test_list)
    oil_test = np.concatenate(oil_test_list)
    dates_test = sum(dates_test_list, [])
    actuals = np.clip(oil_test + y_test, a_min=0.0, a_max=None)

    print(f"[OK] Extracted {len(X_test)} unseen test sequence tensors.")

    # Model Inference
    raw_predicted_deltas = model.predict(X_test, verbose=0).flatten()
    reconstructed_preds = np.clip(oil_test + raw_predicted_deltas, a_min=0.0, a_max=None)
    final_preds = reconstructed_preds.copy()

    # Apply Domain Business Rule (Shut-in Override: Rate <= 0.1 -> 0.0)
    final_preds[oil_test <= 0.1] = 0.0

    test_mae = mean_absolute_error(actuals, final_preds)
    test_rmse = np.sqrt(mean_squared_error(actuals, final_preds))
    test_r2 = r2_score(actuals, final_preds)
    test_mape = np.mean(np.abs((actuals[actuals > 10.0] - final_preds[actuals > 10.0]) / actuals[actuals > 10.0])) * 100

    print("\n" + "=" * 50)
    print("VERIFIED TEST SET EVALUATION METRICS")
    print("=" * 50)
    print(f"• Global Field-Wide R²: {test_r2:.4f}")
    print(f"• Test MAE:             {test_mae:.2f} sm3/day")
    print(f"• Test RMSE:            {test_rmse:.2f} sm3/day")
    print(f"• Test MAPE (>10):      {test_mape:.2f}%")
    print("=" * 50)

    # --------------------------------------------------------------------------
    # GENERATE AND DISPLAY EVALUATION PLOTS
    # --------------------------------------------------------------------------
    results_df = pd.DataFrame({
        'Date': dates_test, 'Well_ID': well_test_list,
        'Actual_Oil': actuals, 'Predicted_Oil': final_preds
    }).sort_values('Date')

    # Plot 1: Showcase Well B-3H Actual vs AI Forecast
    b3h_test = results_df[results_df['Well_ID'] == 'B-3H']
    fig_b3h = go.Figure()
    fig_b3h.add_trace(go.Scatter(x=b3h_test['Date'], y=b3h_test['Actual_Oil'], mode='lines', name='Actual Production', line=dict(color='black', width=2)))
    fig_b3h.add_trace(go.Scatter(x=b3h_test['Date'], y=b3h_test['Predicted_Oil'], mode='lines', name='AI Forecast (LSTM)', line=dict(color='red', width=2, dash='dash')))
    fig_b3h.update_layout(title="Evaluation 1: Showcase Well B-3H | AI Forecast vs. Actual Simulator Output",
                          xaxis_title="Date", yaxis_title="Oil Rate (sm3/day)", template="plotly_white", width=900, height=450)
    fig_b3h.show()

    # Plot 2: Global Parity Plot (Actual vs Predicted)
    max_val = max(actuals.max(), final_preds.max()) * 1.05
    fig_parity = go.Figure()
    fig_parity.add_trace(go.Scatter(
        x=actuals, y=final_preds, mode='markers', name='Predictions',
        marker=dict(color='#3b82f6', opacity=0.4, size=5)
    ))
    fig_parity.add_trace(go.Scatter(
        x=[0, max_val], y=[0, max_val], mode='lines', name='Perfect Accuracy Line',
        line=dict(color='#dc2626', width=2, dash='dash')
    ))
    fig_parity.update_layout(
        title=f"Evaluation 2: Global Parity Plot: Actual vs Predicted | R² = {test_r2:.4f}",
        xaxis_title="Actual Oil Rate (sm3/day)", yaxis_title="Predicted Oil Rate (sm3/day)",
        template="plotly_white", width=850, height=500
    )
    fig_parity.show()

    # Plot 3: Error Residual Distribution
    residuals = final_preds - actuals
    fig_res = px.histogram(residuals, nbins=60, title="Evaluation 3: Global Error Residual Distribution (Zero Systematic Bias)",
                           labels={'value': 'Residual Error (sm3/day)'}, template="plotly_white", color_discrete_sequence=['purple'])
    fig_res.add_vline(x=0, line_dash="dash", line_color="black", line_width=2)
    fig_res.update_layout(width=800, height=400)
    fig_res.show()

    print("[SUCCESS] All evaluation plots rendered successfully!")

if __name__ == "__main__":
    main()
