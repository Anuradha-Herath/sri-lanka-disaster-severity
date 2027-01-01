# 🇱🇰 Sri Lanka Disaster Relief-Severity Predictor

**CM4371 – Machine Learning & Pattern Recognition (Individual Continuous Assessment)**

An end-to-end machine learning application that predicts **Disaster Relief-Severity Tiers** (`Low`, `Moderate`, `High`) across all **25 districts of Sri Lanka** by combining official historical disaster records from the **UNDRR / Disaster Management Centre (DMC) DesInventar Sri Lanka** database with **pre-event ERA5 hydrometeorological features** from the **Open-Meteo Historical Weather API**.

---

## Published Dataset
- **Cleaned & Weather-Enriched Dataset (CSV):** [data/processed/sri_lanka_disaster_weather_1990_2014.csv](https://github.com/Anuradha-Herath/sri-lanka-disaster-severity/blob/main/data/processed/sri_lanka_disaster_weather_1990_2014.csv) (**15,349 records × 28 columns**, `1990-01-01` to `2014-09-12`, all 25 Sri Lankan districts, 10 weather/geophysical hazards, 0 missing values).
- **Data Card:** [DATASET_CARD.md](https://github.com/Anuradha-Herath/sri-lanka-disaster-severity/blob/main/DATASET_CARD.md)

---

## Model Comparison (20% Stratified Holdout Test Set — 3,070 Events)

All models use `class_weight="balanced"` (or CatBoost `auto_class_weights="Balanced"`) to handle the minority `Low` class (9.3%) without data leakage.

| Model | Accuracy | Macro F1 | Weighted F1 | High-Severity Recall | ROC-AUC (OvR) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (Baseline) | 0.6925 | 0.6616 | 0.6990 | 0.7122 | 0.8545 |
| Decision Tree (Baseline) | 0.7179 | 0.6965 | 0.7201 | 0.7122 | 0.8561 |
| **Tuned LightGBM (Selected)** | **0.7537** | **0.7301** | **0.7558** | **0.7995** | **0.8898** |
| Tuned CatBoost | 0.7456 | 0.7239 | 0.7474 | 0.7833 | 0.8869 |
| Stacking Ensemble (LGBM + CatBoost) | 0.7524 | 0.7281 | 0.7546 | **0.8003** | **0.8908** |

- **Selected Model:** **Tuned LightGBM** (`+6.85 pp` Macro-F1 and `+8.73 pp` High-Severity Recall over Logistic Regression), paired with **SHAP (`TreeExplainer`)** for both global and live per-prediction explainability.

---

## Setup & Run Locally

```bash
git clone https://github.com/Anuradha-Herath/sri-lanka-disaster-severity.git
cd sri-lanka-disaster-severity
pip install -r requirements.txt
python -m streamlit run app.py
```

The Streamlit app launches locally at `http://localhost:8501` with 4 one-click Sri Lankan disaster presets, interactive district/hazard/weather sliders, predicted relief-severity guidance, and live SHAP feature-driver charts.

### Reproduce Full Data & Training Pipeline (Optional)
```bash
python scripts/extract_desinventar.py
python scripts/build_dataset.py
python scripts/eda.py
python scripts/train_models.py
```

---

## Repository Structure
```text
sri-lanka-disaster-severity/
├── app.py                              # Interactive Streamlit ML app with live SHAP
├── DATASET_CARD.md                     # Public dataset documentation & limitations
├── requirements.txt                    # Python dependencies
├── src/
│   └── features.py                     # Shared Sri Lanka district metadata & feature engineering
├── scripts/
│   ├── extract_desinventar.py          # Downloads & parses UNDRR/DMC DesInventar Sri Lanka data
│   ├── build_dataset.py                # Enriches events with Open-Meteo ERA5 pre-event weather
│   ├── eda.py                          # Generates EDA plots
│   └── train_models.py                 # Trains baselines, LightGBM, CatBoost, Stacking & SHAP
├── data/processed/
│   └── sri_lanka_disaster_weather_1990_2014.csv
├── models/
│   ├── best_model.joblib               # Trained Tuned LightGBM Pipeline
│   └── model_meta.json                 # Model metadata, parameters & metrics
└── reports/
    ├── model_comparison.csv
    ├── metrics.json
    └── figures/                        # EDA, model comparison, confusion matrix & SHAP plots
```

---

## Data Sources & Citations
- **Disaster Loss & Damage Data:** UNDRR / Disaster Management Centre (DMC) of Sri Lanka via HDX — https://data.humdata.org/dataset/disaster-loss-and-damage-dataset-for-sri-lanka
- **Historical Weather Data:** Open-Meteo Historical Weather API (ERA5 Reanalysis) — https://open-meteo.com/en/docs/historical-weather-api
- **Libraries:** `scikit-learn`, `lightgbm`, `catboost`, `shap`, `streamlit`, `pandas`, `matplotlib`, `seaborn`
