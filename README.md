# Sri Lanka Disaster Relief-Severity Predictor

CM4371 – Machine Learning & Pattern Recognition Individual Project.

## Overview
Predicts disaster relief-severity tiers across Sri Lankan districts by combining official historical disaster records from the Disaster Management Centre (DMC) **DesInventar Sri Lanka** database with pre-event hydrometeorological features from the **Open-Meteo Historical Weather API**.

## Data Sources
- **Disaster Records:** UNDRR / DMC Sri Lanka DesInventar (`DI_export_lka.zip`)
- **Pre-Event Weather:** Open-Meteo Historical Weather API (`archive-api.open-meteo.com`)

## Setup
```bash
pip install -r requirements.txt
python scripts/extract_desinventar.py
```
