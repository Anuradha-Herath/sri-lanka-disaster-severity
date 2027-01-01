# Dataset Card: Sri Lanka Historical Disaster & Pre-Event Weather Dataset (1990–2014)

## Overview
A cleaned, ML-ready Sri Lankan dataset combining **15,349 official hydrometeorological and geophysical disaster records** across all **25 districts of Sri Lanka** (`1990-01-01` to `2014-09-12`) with **pre-event daily weather features** derived from ERA5 atmospheric reanalysis.

This dataset was compiled to model **disaster relief-severity tiers** (`Low`, `Moderate`, `High`) from location, Sri Lankan monsoon seasonality, hazard type, and pre-event rainfall, wind, temperature, and evapotranspiration conditions.

---

## Sources & Attribution
1. **Disaster Records:** UNDRR / Disaster Management Centre (DMC) of Sri Lanka — *Disaster Loss and Damage Dataset for Sri Lanka (DesInventar)*, accessed via the Humanitarian Data Exchange (HDX):
   - https://data.humdata.org/dataset/disaster-loss-and-damage-dataset-for-sri-lanka
2. **Pre-Event Weather Features:** Open-Meteo Historical Weather API (ERA5 Reanalysis), queried at each Sri Lankan district's administrative centroid (`Asia/Colombo` timezone):
   - https://open-meteo.com/en/docs/historical-weather-api

---

## Dataset Summary
- **File:** `data/processed/sri_lanka_disaster_weather_1990_2014.csv`
- **Records:** `15,349` rows × `28` columns (`0` missing values)
- **Time Span:** `1990-01-01` to `2014-09-12`
- **Geographic Coverage:** All 25 districts across all 9 provinces of Sri Lanka
- **Hazard Types (10):** Flood (5,467), Strong Wind (2,588), Rains (2,415), Landslide (1,503), Gale (1,281), Drought (1,239), Lightning (451), Land Subsidence (157), Cutting Failure (138), Cyclone (110)

### Target Distribution (`severity_tier`)
| Class | Code | Count | Share |
|---|---:|---:|---:|
| `Low` | `0` | 1,434 | 9.3% |
| `Moderate` | `1` | 7,728 | 50.3% |
| `High` | `2` | 6,187 | 40.3% |

---

## Column Descriptions

### 1. Spatial, Temporal & Hazard Features (Input Features)
| Column | Type | Description |
|---|---|---|
| `event_date` | string | Date of disaster event (`YYYY-MM-DD`, parsed from raw `DD/MM/YYYY`) |
| `year` | int | Calendar year (`1990`–`2014`) |
| `month` | int | Calendar month (`1`–`12`) |
| `day_of_year` | int | Day of year (`1`–`366`) |
| `monsoon_season` | string | Sri Lankan monsoon regime: `SW_Monsoon` (May–Sep), `NE_Monsoon` (Dec–Feb), `Inter_Monsoon_1` (Mar–Apr), `Inter_Monsoon_2` (Oct–Nov) |
| `district` | string | Official Sri Lankan district name (25 districts) |
| `province` | string | Official Sri Lankan province name (9 provinces) |
| `climate_zone` | string | Sri Lankan agro-climatic zone (`Wet`, `Intermediate`, `Dry`) |
| `latitude` | float | District centroid latitude |
| `longitude` | float | District centroid longitude |
| `hazard_type` | string | Standardized disaster hazard category (10 classes) |

### 2. Pre-Event Hydrometeorological Features (Input Features — Strictly Backward-Looking)
All rolling windows end on `event_date` (day `t`) to prevent future data leakage.
| Column | Type | Description |
|---|---|---|
| `rain_event_day_mm` | float | Total precipitation on the event day (mm) |
| `rain_3d_sum_mm` | float | 3-day cumulative precipitation up to event day (mm) |
| `rain_7d_sum_mm` | float | 7-day cumulative precipitation up to event day (mm) |
| `rain_14d_sum_mm` | float | 14-day cumulative precipitation up to event day (mm) |
| `rain_7d_max_daily_mm` | float | Maximum single-day rainfall within the 7-day window (mm) |
| `wind_3d_max_kmh` | float | Maximum daily wind speed (10m) in the 3-day window (km/h) |
| `temp_7d_mean_c` | float | 7-day mean daily temperature (°C) |
| `et0_7d_sum_mm` | float | 7-day cumulative FAO reference evapotranspiration (mm) |

### 3. Outcome / Impact Columns (**DO NOT USE AS MODEL INPUTS**)
Retained for transparency and alternative regression tasks. Must be excluded from features when predicting `severity_tier` to avoid target leakage.
| Column | Type | Description |
|---|---|---|
| `deaths` | int | Recorded fatalities |
| `injured` | int | Recorded injuries |
| `houses_destroyed` | int | Residential buildings completely destroyed |
| `houses_damaged` | int | Residential buildings partially damaged |
| `total_houses_impacted` | int | `houses_destroyed + houses_damaged` |
| `affected` | int | Number of people affected |
| `evacuated` | int | Number of people evacuated |

### 4. Target Variables
| Column | Type | Description |
|---|---|---|
| `severity_tier` | string | Relief-severity class (`Low`, `Moderate`, `High`) |
| `severity_code` | int | Encoded severity class (`0` = Low, `1` = Moderate, `2` = High) |

### Severity Tier Definition
- **`High` (`2`):** `deaths >= 1` OR `houses_destroyed >= 2` OR `total_houses_impacted >= 10` OR `affected >= 100`
- **`Moderate` (`1`):** Not High, AND (`injured >= 1` OR `total_houses_impacted >= 1` OR `affected >= 10`)
- **`Low` (`0`):** Remaining logged impact events (`deaths == 0`, `injured == 0`, `total_houses_impacted == 0`, `affected < 10`)

---

## Known Limitations
1. **District-centroid weather resolution:** Open-Meteo ERA5 values are queried at each district's administrative centroid rather than exact Grama Niladhari (GN) division coordinates, which can smooth out localized micro-scale rainfall or landslide triggers in hilly districts (e.g., Nuwara Eliya, Badulla, Ratnapura).
2. **Historical coverage (1990–2014):** The UNDRR HDX DesInventar export ends in September 2014; post-2014 disaster events (e.g., 2016/2017 floods) are not included.
3. **Reporting bias:** DesInventar relies on government and media reports; minor incidents in earlier years or remote northern/eastern districts during the civil conflict period may be under-reported.
4. **Class imbalance:** `Low` severity represents 9.3% of records; models should use stratified splits, class weighting or resampling inside training folds, and Macro-F1 / per-class Recall rather than raw accuracy alone.
