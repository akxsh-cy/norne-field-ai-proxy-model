import os
import pandas as pd
import numpy as np
import config

def main():
    print("Starting data processing...")
    
    # Ensure directories exist
    os.makedirs(os.path.dirname(config.PROCESSED_DATA_PATH), exist_ok=True)
    
    if not os.path.exists(config.RAW_DATA_PATH):
        print(f"❌ ERROR: Please place 'norne_raw.csv' inside {os.path.dirname(config.RAW_DATA_PATH)}")
        return

    print(f"Loading raw data from {config.RAW_DATA_PATH}...")
    df_raw = pd.read_csv(config.RAW_DATA_PATH)

    # 1. FIX DATES & RESTRUCTURE
    df_raw['Date'] = pd.to_datetime(df_raw[['YEAR', 'MONTH', 'DAY']])
    df_multi = pd.DataFrame()
    well_columns = [col for col in df_raw.columns if col.startswith('WOPR:')]
    
    for col in well_columns:
        well_name = col.split(':')[1]
        temp = pd.DataFrame({
            'Date': df_raw['Date'],
            'Well_ID': well_name,
            'Oil_Rate': df_raw[f'WOPR:{well_name}'],
            'Gas_Rate': df_raw[f'WGPR:{well_name}'],
            'Water_Rate': df_raw[f'WWPR:{well_name}'],
            'Pressure': df_raw[f'WBHP:{well_name}']
        })
        temp['Oil_Rate'] = temp['Oil_Rate'].clip(lower=0)
        temp['Pressure'] = temp['Pressure'].interpolate(method='linear')
        temp = temp.dropna(subset=['Pressure'])
        df_multi = pd.concat([df_multi, temp], ignore_index=True)

    df_multi = df_multi.sort_values(by=['Well_ID', 'Date']).set_index('Date')

    # 2. CALCULATE 10 PHYSICS FEATURES
    print("Calculating 10 physics-informed features...")
    df_multi['Oil_Change'] = df_multi.groupby('Well_ID')['Oil_Rate'].diff()
    df_multi['Gas_Change'] = df_multi.groupby('Well_ID')['Gas_Rate'].diff()
    df_multi['Water_Change'] = df_multi.groupby('Well_ID')['Water_Rate'].diff()
    df_multi['Pressure_Change'] = df_multi.groupby('Well_ID')['Pressure'].diff()
    df_multi['Oil_Change_Lag1'] = df_multi.groupby('Well_ID')['Oil_Change'].shift(1)
    df_multi['Pressure_Change_Lag1'] = df_multi.groupby('Well_ID')['Pressure_Change'].shift(1)
    df_multi['Oil_Change_3D_Mean'] = df_multi.groupby('Well_ID')['Oil_Change'].transform(lambda x: x.rolling(3).mean())
    
    # Advanced Features
    df_multi['Shutin_Flag'] = df_multi.groupby('Well_ID')['Oil_Rate'].transform(
        lambda x: ((x.diff() / x.shift(1).abs()) < -0.40).astype(float)
    )
    df_multi['Oil_Velocity'] = df_multi.groupby('Well_ID')['Oil_Change'].diff()
    df_multi['Oil_Norm_30D'] = df_multi.groupby('Well_ID')['Oil_Rate'].transform(
        lambda x: x / (x.rolling(30).max() + 1e-5)
    )

    df_multi['Target_Oil_NextDay'] = df_multi.groupby('Well_ID')['Oil_Rate'].shift(-1)
    df_multi['Target_Delta'] = df_multi['Target_Oil_NextDay'] - df_multi['Oil_Rate']
    df_multi = df_multi.dropna()

    # 3. SAVE TO PROCESSED
    df_multi.to_csv(config.PROCESSED_DATA_PATH, index=True)
    print(f"✅ Success! Processed data saved to {config.PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    main()
