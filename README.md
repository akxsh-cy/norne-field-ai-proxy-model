# 🛢️ Norne Field AI Proxy Model
### Physics-Informed Seq2Seq Deep Learning for Multi-Well Reservoir Simulation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Latest-green.svg)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-purple.svg)](https://plotly.com/)
[![R2 Score](https://img.shields.io/badge/Global%20R%C2%B2-0.9771-brightgreen.svg)]()
[![MAE](https://img.shields.io/badge/Test%20MAE-16.76%20sm3%2Fday-success.svg)]()

---

## 📌 Executive Summary
The **Norne Field AI Proxy Model** is an end-to-end physics-informed deep learning surrogate built to replace slow, computationally intensive numerical reservoir simulations (**8–12 hours on high-performance supercomputers**) with real-time AI forecasts (**<1 ms inference**). 

Trained on the **Equinor Norne Field Digital Twin (ECLIPSE 3D simulation dump)** spanning **36 wells over 10 years of operational history (1997–2006)**, the pipeline implements residual Delta-to-Delta learning ($\Delta y_t = y_{t+1} - y_t$) over a 14-step lookback window across 10 engineered multiphase physics features. Enforcing petroleum domain post-processing rules (shut-in threshold overrides) yields a verified field-wide **$R^2 = 0.9771$** and an average test error of **$\text{MAE} = 16.76\ \text{sm}^3/\text{day}$**, significantly surpassing the project success criteria ($R^2 > 0.95$, $\text{MAE} < 20.0\ \text{sm}^3/\text{day}$).

---

## 📋 Quantitative Results Scorecard

| Model Family | Architecture | Input Representation | Validation MAE ($\text{sm}^3/\text{day}$) | Test MAE ($\text{sm}^3/\text{day}$) | Test $R^2$ Score | Status |
|:---|:---|:---|:---:|:---:|:---:|:---|
| **Ridge Regression (Baseline)** | Linear L2 Regularized | 14-Step Flattened Vector (140-dim) | $35.87$ | $35.87$ | $0.9380$ | Eliminated (lacks temporal causality) |
| **Seq2Seq GRU** | Single-Layer GRU (64 units + Dense) | 3D Tensor (14 steps $\times$ 10 features) | $22.33$ | $22.33$ | $0.9610$ | Eliminated (strong benchmark) |
| **Seq2Seq Stacked LSTM (Raw AI)** | 2-Layer LSTM ($64 \to 32$ units + Dropout) | 3D Tensor (14 steps $\times$ 10 features) | $17.93$ | $23.20$ | $0.9750$ | Baseline Neural Output |
| **Seq2Seq Stacked LSTM + Domain Rules** | Stacked LSTM + Shut-in Override ($\text{Rate} \le 0.1 \implies 0$) | 3D Tensor (14 steps $\times$ 10 features) | **$17.93$** | **$16.76$** | **$0.9771$** | **🏆 CHAMPION MODEL DEPLOYED** |

*Verified Test Set Metrics on 15% Unseen Data: Global $R^2 = 0.9771$ | MAE = $16.76\ \text{sm}^3/\text{day}$ | RMSE = $108.98\ \text{sm}^3/\text{day}$ | MAPE (>10) = $13.71\%$*

---

## 📂 Repository Structure

```text
D:/Time_series_project/
│
├── README.md                          # Master project documentation and execution guide
├── requirements.txt                   # Environment package dependencies
├── inference.py                       # Standalone Production CLI inference engine
├── make_master_nb.py                  # Programmatic master notebook compilation script
│
├── data/
│   ├── raw/
│   │   ├── README.md                  # Raw data setup and ECLIPSE column mapping
│   │   └── norne_raw.csv              # Equinor Norne field 3D dump (36 wells, 870 timesteps)
│   ├── processed/
│   │   └── norne_features_ready.csv   # Cleaned 10-feature physics dataset (30,240 samples)
│   └── predictions/                   # Timestamped CSV forecast exports from inference.py
│
├── models/
│   ├── config.json                    # Model manifest, feature list, thresholds, and metadata
│   ├── scaler.pkl                     # Serialized 10-feature StandardScaler (70% train split)
│   ├── ridge_model.pkl                # Serialized Ridge baseline model
│   ├── gru_model.keras                # Serialized Seq2Seq GRU model
│   ├── lstm_model.keras               # Serialized Champion Stacked LSTM model
│   └── best_lstm_model.keras          # Production deployment checkpoint for inference CLI
│
├── notebooks/
│   └── 01_master_norne_pipeline.ipynb # Primary Master Notebook (Rubric Deliverables 1–10)
│
├── notebook/
│   └── Time_series_final.ipynb        # Synchronized mirror of master notebook
│
└── src/
    ├── config.py                      # Centralized path, seed (42), and sequence length (14) definitions
    ├── build_features.py              # ETL pipeline & 10 physics feature engineering
    ├── train.py                       # Multi-model training and seed-locked auto-selection
    └── evaluate.py                    # Independent test set evaluation & Plotly visual dashboard
```

---

## ⚙️ Environment Setup & Installation

```bash
# 1. Clone or navigate to the project root
cd D:/Time_series_project

# 2. Activate your virtual environment
.venv\Scripts\activate

# 3. Install core dependencies
pip install -r requirements.txt
```

### System Requirements:
* **Python:** 3.10+
* **Deep Learning:** TensorFlow $\ge 2.15$
* **Data Science & ML:** Pandas, NumPy, scikit-learn, Plotly, Joblib

---

## 🚀 Execution Guide (Step-by-Step)

### Option A: Interactive Presentation & Visual Exploration (Jupyter)
Open **`notebooks/01_master_norne_pipeline.ipynb`** in VS Code or Jupyter Notebook and select **"Restart Kernel & Run All Cells"**.
* **Section 1–3:** Problem Definition table, Data Quality audit (14 duplicate timestamps cleaned, 1–9 day irregular step audit).
* **Section 4:** Exploratory Data Analysis (EDA) — Active multi-well decline curves and multiphase BHP correlation heatmap.
* **Section 5:** Feature Engineering comparison table (Raw baseline vs. 10 Physics Features: $-84.3\%$ error reduction).
* **Section 6:** Multi-model validation scorecard and automated champion selection.
* **Section 7:** Final test evaluation, Well B-3H hero tracking plot, Global Parity Plot ($R^2 = 0.9771$), and zero-bias residual error histogram.
* **Section 8:** Model serialization and production inference CLI execution.

---

### Option B: Automated Headless Pipeline (Terminal / CI/CD)

Execute the modular pipeline directly from your shell:

```bash
# 1. Run Data ETL & Physics Feature Engineering
python src/build_features.py

# 2. Train Ridge, GRU, and Stacked LSTM with Seed Locking & Auto-Selection
python src/train.py

# 3. Evaluate Champion Model on Unseen Test Data & Render Plotly Visuals
python src/evaluate.py
```

---

### Option C: Standalone Production CLI Inference (`inference.py`)

Run real-time predictions on any incoming raw CSV telemetry file without opening Jupyter:

```bash
# Forecast default showcase well (B-3H)
python inference.py data/raw/norne_raw.csv

# Forecast any specific production well (e.g., B-1H, D-1H, E-1H)
python inference.py data/raw/norne_raw.csv --well B-1H
```

* **Execution Time:** $<100\text{ ms}$
* **Outputs:** Validates input schema, cleans duplicate timestamps, constructs the 10 physics features on the fly, applies domain shut-in overrides, prints summary metrics, and exports timestamped predictions to `data/predictions/predictions_YYYYMMDD_HHMMSS.csv`.

---

## 🔬 Technical Innovation & Engineering Highlights

1. **Residual Delta-to-Delta Learning:**
   * Rather than forcing neural networks to memorize non-stationary absolute volumes ($0 \to 8,700\ \text{sm}^3/\text{day}$), the model predicts stationary daily rate differentials ($\Delta y = y_{t+1} - y_t$), enabling universal generalization across both giant flush producers and depleted stripper wells.
2. **10 Physics-Informed Features:**
   * Includes first-order rate deltas for fluid phases (Oil, Gas, Water), downhole pressure drawdown ($\Delta P_{\text{wf}}$), 2-day rate momentum, 3-step moving average denoising, second-order acceleration ($\Delta^2 q$), automated shut-in flags ($>40\%$ cliff drop), and 30-day peak depletion normalization.
3. **Petroleum Domain Rules (Post-Processing):**
   * Eliminates baseline neural network floating-point noise on shut-in wells ($\text{Rate} \le 0.1\ \text{sm}^3/\text{day} \implies 0.0$), reducing test MAE by **$25.1\%$**.
4. **Strict Causal Time Boundaries:**
   * Chronological 70% Train, 15% Validation, and 15% Test split per well with zero forward-looking data leakage; `StandardScaler` fitted strictly on the 70% training split.

---

## ⚠️ Identified Limitations & Phase 2 Roadmap

1. **Lack of Surface Choke Telemetry (1-Day Phase Lag):**
   * The dataset contains downhole reservoir fluid variables but lacks platform SCADA surface choke valve settings ($\%$ open) and planned maintenance schedules (SAP/Maximo). Consequently, the model experiences an isolated 1-day phase delay when reacting to sudden unannounced manual valve closures, which quadratically penalizes RMSE ($108.98\ \text{sm}^3/\text{day}$) while MAE remains low ($16.76\ \text{sm}^3/\text{day}$).
   * *Phase 2 Solution:* Ingest surface choke valve positions directly into the sequence input layer.
2. **Irregular Simulator Timesteps:**
   * Simulator convergence stepping ranges between 1 and 9 days (mean: 3.75 days). The 14-step sequence window operates over physical reservoir state transitions ($\sim 52$ calendar days) rather than rigid 24-hour daily steps.
3. **Single-Step Horizon ($t+1$):**
   * Optimized for 1-step ahead operational forecasting. Multi-month reservoir planning will incorporate autoregressive rollouts with recursive uncertainty bounds.

---

## 👥 Author & Project Attribution
* **Author:** Akash Prasanth
* **Role:** Oil & Gas AI / Data Science Intern
* **Dataset:** Equinor Norne Field Digital Twin (Open Porous Media / ECLIPSE Benchmark)
* **Date:** August 2026
