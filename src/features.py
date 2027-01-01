"""Shared feature schema and domain feature engineering for training and inference."""

import numpy as np
import pandas as pd

CLASS_LABELS = ["Low", "Moderate", "High"]

CATEGORICAL_FEATURES = [
    "district",
    "province",
    "climate_zone",
    "monsoon_season",
    "hazard_type",
]

NUMERIC_FEATURES = [
    "month",
    "day_of_year",
    "latitude",
    "longitude",
    "rain_event_day_mm",
    "rain_3d_sum_mm",
    "rain_7d_sum_mm",
    "rain_14d_sum_mm",
    "rain_7d_max_daily_mm",
    "wind_3d_max_kmh",
    "temp_7d_mean_c",
    "et0_7d_sum_mm",
    "rain_intensity_ratio",
    "moisture_balance_7d",
    "month_sin",
    "month_cos",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

DISTRICT_INFO: dict[str, dict] = {
    "Colombo": {"province": "Western", "climate_zone": "Wet", "latitude": 6.9271, "longitude": 79.8612},
    "Gampaha": {"province": "Western", "climate_zone": "Wet", "latitude": 7.0840, "longitude": 80.0098},
    "Kalutara": {"province": "Western", "climate_zone": "Wet", "latitude": 6.5854, "longitude": 79.9607},
    "Kandy": {"province": "Central", "climate_zone": "Wet", "latitude": 7.2906, "longitude": 80.6337},
    "Matale": {"province": "Central", "climate_zone": "Intermediate", "latitude": 7.4675, "longitude": 80.6234},
    "Nuwara Eliya": {"province": "Central", "climate_zone": "Wet", "latitude": 6.9497, "longitude": 80.7891},
    "Galle": {"province": "Southern", "climate_zone": "Wet", "latitude": 6.0535, "longitude": 80.2210},
    "Matara": {"province": "Southern", "climate_zone": "Wet", "latitude": 5.9549, "longitude": 80.5550},
    "Hambantota": {"province": "Southern", "climate_zone": "Dry", "latitude": 6.1429, "longitude": 81.1212},
    "Jaffna": {"province": "Northern", "climate_zone": "Dry", "latitude": 9.6615, "longitude": 80.0255},
    "Mannar": {"province": "Northern", "climate_zone": "Dry", "latitude": 8.9810, "longitude": 79.9044},
    "Vavuniya": {"province": "Northern", "climate_zone": "Dry", "latitude": 8.7542, "longitude": 80.4982},
    "Mullaitivu": {"province": "Northern", "climate_zone": "Dry", "latitude": 9.2671, "longitude": 80.8142},
    "Kilinochchi": {"province": "Northern", "climate_zone": "Dry", "latitude": 9.3803, "longitude": 80.3770},
    "Batticaloa": {"province": "Eastern", "climate_zone": "Dry", "latitude": 7.7310, "longitude": 81.6747},
    "Ampara": {"province": "Eastern", "climate_zone": "Dry", "latitude": 7.2975, "longitude": 81.6820},
    "Trincomalee": {"province": "Eastern", "climate_zone": "Dry", "latitude": 8.5874, "longitude": 81.2152},
    "Kurunegala": {"province": "North Western", "climate_zone": "Intermediate", "latitude": 7.4863, "longitude": 80.3623},
    "Puttalam": {"province": "North Western", "climate_zone": "Dry", "latitude": 8.0408, "longitude": 79.8394},
    "Anuradhapura": {"province": "North Central", "climate_zone": "Dry", "latitude": 8.3114, "longitude": 80.4037},
    "Polonnaruwa": {"province": "North Central", "climate_zone": "Dry", "latitude": 7.9403, "longitude": 81.0188},
    "Badulla": {"province": "Uva", "climate_zone": "Intermediate", "latitude": 6.9934, "longitude": 81.0550},
    "Monaragala": {"province": "Uva", "climate_zone": "Intermediate", "latitude": 6.8728, "longitude": 81.3507},
    "Ratnapura": {"province": "Sabaragamuwa", "climate_zone": "Wet", "latitude": 6.6828, "longitude": 80.3992},
    "Kegalle": {"province": "Sabaragamuwa", "climate_zone": "Wet", "latitude": 7.2513, "longitude": 80.3464},
}


def get_monsoon_season(month: int) -> str:
    if month in (5, 6, 7, 8, 9):
        return "SW_Monsoon"
    if month in (12, 1, 2):
        return "NE_Monsoon"
    if month in (3, 4):
        return "Inter_Monsoon_1"
    return "Inter_Monsoon_2"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["rain_intensity_ratio"] = out["rain_3d_sum_mm"] / (out["rain_14d_sum_mm"] + 1.0)
    out["moisture_balance_7d"] = out["rain_7d_sum_mm"] - out["et0_7d_sum_mm"]
    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
    return out
