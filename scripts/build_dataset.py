"""Build the weather-enriched Sri Lanka Disaster Relief-Severity dataset (1990-2014)."""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "desinventar_lka_raw.csv"
WEATHER_CACHE = ROOT / "data" / "raw" / "district_daily_weather_1990_2014.csv"
OUT_CSV = ROOT / "data" / "processed" / "sri_lanka_disaster_weather_1990_2014.csv"

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"

# Verified mapping of UNDRR/DMC DesInventar Sri Lanka district codes -> (district, province, climate_zone, lat, lon)
DISTRICT_META: dict[str, tuple[str, str, str, float, float]] = {
    "lka001001": ("Colombo", "Western", "Wet", 6.9271, 79.8612),
    "lka001002": ("Gampaha", "Western", "Wet", 7.0840, 80.0098),
    "lka001003": ("Kalutara", "Western", "Wet", 6.5854, 79.9607),
    "lka002001": ("Kandy", "Central", "Wet", 7.2906, 80.6337),
    "lka002002": ("Matale", "Central", "Intermediate", 7.4675, 80.6234),
    "lka002003": ("Nuwara Eliya", "Central", "Wet", 6.9497, 80.7891),
    "lka003001": ("Galle", "Southern", "Wet", 6.0535, 80.2210),
    "lka003002": ("Matara", "Southern", "Wet", 5.9549, 80.5550),
    "lka003003": ("Hambantota", "Southern", "Dry", 6.1429, 81.1212),
    "lka004001": ("Jaffna", "Northern", "Dry", 9.6615, 80.0255),
    "lka004002": ("Mannar", "Northern", "Dry", 8.9810, 79.9044),
    "lka004003": ("Vavuniya", "Northern", "Dry", 8.7542, 80.4982),
    "lka004004": ("Mullaitivu", "Northern", "Dry", 9.2671, 80.8142),
    "lka004005": ("Kilinochchi", "Northern", "Dry", 9.3803, 80.3770),
    "lka005001": ("Batticaloa", "Eastern", "Dry", 7.7310, 81.6747),
    "lka005002": ("Ampara", "Eastern", "Dry", 7.2975, 81.6820),
    "lka005003": ("Trincomalee", "Eastern", "Dry", 8.5874, 81.2152),
    "lka006001": ("Kurunegala", "North Western", "Intermediate", 7.4863, 80.3623),
    "lka006002": ("Puttalam", "North Western", "Dry", 8.0408, 79.8394),
    "lka007001": ("Anuradhapura", "North Central", "Dry", 8.3114, 80.4037),
    "lka007002": ("Polonnaruwa", "North Central", "Dry", 7.9403, 81.0188),
    "lka008001": ("Badulla", "Uva", "Intermediate", 6.9934, 81.0550),
    "lka008002": ("Monaragala", "Uva", "Intermediate", 6.8728, 81.3507),
    "lka009001": ("Ratnapura", "Sabaragamuwa", "Wet", 6.6828, 80.3992),
    "lka009002": ("Kegalle", "Sabaragamuwa", "Wet", 7.2513, 80.3464),
}

TARGET_HAZARDS = [
    "FLOOD",
    "STRONG WIND",
    "RAINS",
    "DROUGHT",
    "LANDSLIDE",
    "GALE",
    "LIGHTNING",
    "LAND SUBSIDENCE",
    "CYCLONE",
    "CUTTING FAILURE",
]


def load_and_clean_disasters() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV, low_memory=False)
    # Raw DesInventar column is named 'Date (YMD)' but formatted as DD/MM/YYYY
    df["event_date"] = pd.to_datetime(df["Date (YMD)"], format="%d/%m/%Y", errors="coerce")
    df = df[df["Event"].isin(TARGET_HAZARDS)].copy()
    df = df[df["event_date"].between("1990-01-01", "2014-12-31")]
    df = df[df["Code District"].isin(DISTRICT_META)]

    meta = df["Code District"].map(DISTRICT_META)
    df["district"] = meta.map(lambda x: x[0])
    df["province"] = meta.map(lambda x: x[1])
    df["climate_zone"] = meta.map(lambda x: x[2])
    df["latitude"] = meta.map(lambda x: x[3])
    df["longitude"] = meta.map(lambda x: x[4])
    df["hazard_type"] = df["Event"].str.strip().str.title()
    df["location"] = df["Location"].fillna("").astype(str).str.strip()

    impact_map = {
        "Deaths": "deaths",
        "Injured": "injured",
        "Houses Destroyed": "houses_destroyed",
        "Houses Damaged": "houses_damaged",
        "Affected": "affected",
        "Evacuated": "evacuated",
    }
    for src, dst in impact_map.items():
        df[dst] = pd.to_numeric(df[src], errors="coerce").fillna(0).clip(lower=0).astype(int)

    df["total_houses_impacted"] = df["houses_destroyed"] + df["houses_damaged"]

    # Keep only events with at least one logged impact
    has_impact = (
        df["deaths"] + df["injured"] + df["total_houses_impacted"] + df["affected"] + df["evacuated"]
    ) > 0
    df = df[has_impact].copy()

    df = df.drop_duplicates(
        subset=[
            "event_date", "district", "hazard_type", "location",
            "deaths", "injured", "houses_destroyed", "houses_damaged", "affected",
        ]
    ).reset_index(drop=True)

    keep_cols = [
        "event_date", "district", "province", "climate_zone", "latitude", "longitude",
        "hazard_type", "deaths", "injured", "houses_destroyed", "houses_damaged",
        "total_houses_impacted", "affected", "evacuated",
    ]
    return df[keep_cols]


def fetch_district_weather() -> pd.DataFrame:
    if WEATHER_CACHE.exists():
        cached = pd.read_csv(WEATHER_CACHE, parse_dates=["event_date"])
        if len(cached) >= 200_000:
            print(f"Using cached weather: {WEATHER_CACHE} ({len(cached):,} rows)")
            return cached

    frames = []
    session = requests.Session()
    for i, (code, (district, _, _, lat, lon)) in enumerate(DISTRICT_META.items(), 1):
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": "1989-12-15",
            "end_date": "2014-12-31",
            "daily": "precipitation_sum,temperature_2m_mean,wind_speed_10m_max,et0_fao_evapotranspiration",
            "timezone": "Asia/Colombo",
        }
        for attempt in range(1, 4):
            try:
                resp = session.get(OPEN_METEO_URL, params=params, timeout=45)
                if resp.status_code == 429:
                    time.sleep(2 * attempt)
                    continue
                resp.raise_for_status()
                daily = resp.json()["daily"]
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"Open-Meteo failed for {district}: {exc}") from exc
                time.sleep(2 * attempt)

        wdf = pd.DataFrame({
            "district": district,
            "event_date": pd.to_datetime(daily["time"]),
            "precip": pd.to_numeric(daily["precipitation_sum"], errors="coerce"),
            "temp": pd.to_numeric(daily["temperature_2m_mean"], errors="coerce"),
            "wind": pd.to_numeric(daily["wind_speed_10m_max"], errors="coerce"),
            "et0": pd.to_numeric(daily["et0_fao_evapotranspiration"], errors="coerce"),
        }).sort_values("event_date").reset_index(drop=True)

        # Strictly backward-looking rolling windows ending on event day t (no future leakage)
        wdf["rain_event_day_mm"] = wdf["precip"]
        wdf["rain_3d_sum_mm"] = wdf["precip"].rolling(3, min_periods=1).sum()
        wdf["rain_7d_sum_mm"] = wdf["precip"].rolling(7, min_periods=1).sum()
        wdf["rain_14d_sum_mm"] = wdf["precip"].rolling(14, min_periods=1).sum()
        wdf["rain_7d_max_daily_mm"] = wdf["precip"].rolling(7, min_periods=1).max()
        wdf["wind_3d_max_kmh"] = wdf["wind"].rolling(3, min_periods=1).max()
        wdf["temp_7d_mean_c"] = wdf["temp"].rolling(7, min_periods=1).mean()
        wdf["et0_7d_sum_mm"] = wdf["et0"].rolling(7, min_periods=1).sum()

        frames.append(wdf.drop(columns=["precip", "temp", "wind", "et0"]))
        print(f"  [{i:2d}/25] {district}: {len(wdf):,} daily rows")
        time.sleep(0.3)

    weather = pd.concat(frames, ignore_index=True)
    WEATHER_CACHE.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(WEATHER_CACHE, index=False)
    print(f"Cached weather: {WEATHER_CACHE} ({len(weather):,} rows)")
    return weather


def get_monsoon_season(month: int) -> str:
    if month in (5, 6, 7, 8, 9):
        return "SW_Monsoon"
    if month in (12, 1, 2):
        return "NE_Monsoon"
    if month in (3, 4):
        return "Inter_Monsoon_1"
    return "Inter_Monsoon_2"


def assign_severity(df: pd.DataFrame) -> pd.DataFrame:
    is_high = (
        (df["deaths"] >= 1)
        | (df["houses_destroyed"] >= 2)
        | (df["total_houses_impacted"] >= 10)
        | (df["affected"] >= 100)
    )
    is_mod = (~is_high) & (
        (df["injured"] >= 1)
        | (df["total_houses_impacted"] >= 1)
        | (df["affected"] >= 10)
    )
    df["severity_tier"] = np.select([is_high, is_mod], ["High", "Moderate"], default="Low")
    df["severity_code"] = df["severity_tier"].map({"Low": 0, "Moderate": 1, "High": 2})
    return df


def main() -> None:
    disasters = load_and_clean_disasters()
    print(f"Cleaned disaster events (1990-2014): {len(disasters):,}")

    weather = fetch_district_weather()
    merged = disasters.merge(weather, on=["district", "event_date"], how="inner")

    merged["year"] = merged["event_date"].dt.year
    merged["month"] = merged["event_date"].dt.month
    merged["day_of_year"] = merged["event_date"].dt.dayofyear
    merged["monsoon_season"] = merged["month"].map(get_monsoon_season)
    merged = assign_severity(merged)

    float_cols = [
        "latitude", "longitude", "rain_event_day_mm", "rain_3d_sum_mm",
        "rain_7d_sum_mm", "rain_14d_sum_mm", "rain_7d_max_daily_mm",
        "wind_3d_max_kmh", "temp_7d_mean_c", "et0_7d_sum_mm",
    ]
    merged[float_cols] = merged[float_cols].round(2)
    merged["event_date"] = merged["event_date"].dt.strftime("%Y-%m-%d")

    ordered_cols = [
        # Spatial & temporal input features
        "event_date", "year", "month", "day_of_year", "monsoon_season",
        "district", "province", "climate_zone", "latitude", "longitude", "hazard_type",
        # Pre-event weather input features (Open-Meteo ERA5)
        "rain_event_day_mm", "rain_3d_sum_mm", "rain_7d_sum_mm", "rain_14d_sum_mm",
        "rain_7d_max_daily_mm", "wind_3d_max_kmh", "temp_7d_mean_c", "et0_7d_sum_mm",
        # Outcome / impact columns (DO NOT use as model input features)
        "deaths", "injured", "houses_destroyed", "houses_damaged",
        "total_houses_impacted", "affected", "evacuated",
        # Classification target
        "severity_tier", "severity_code",
    ]
    merged = merged[ordered_cols].sort_values(["event_date", "district"]).reset_index(drop=True)

    # Self-checks
    assert len(merged) >= 5000, f"Expected >=5000 rows, got {len(merged)}"
    assert merged["district"].nunique() == 25, f"Expected 25 districts, got {merged['district'].nunique()}"
    assert merged.isna().sum().sum() == 0, f"Unexpected NaNs:\n{merged.isna().sum()}"
    tier_counts = merged["severity_tier"].value_counts()
    assert (tier_counts >= 500).all(), f"Imbalanced/small tier counts:\n{tier_counts}"

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_CSV, index=False, encoding="utf-8")

    print("\n=== FINAL PROCESSED DATASET ===")
    print(f"Path: {OUT_CSV} ({OUT_CSV.stat().st_size:,} bytes)")
    print(f"Shape: {merged.shape[0]:,} rows x {merged.shape[1]} columns")
    print(f"Date range: {merged['event_date'].min()} to {merged['event_date'].max()}")
    print(f"Districts: {merged['district'].nunique()}")
    print("\nSeverity Tier distribution:")
    for tier in ["Low", "Moderate", "High"]:
        cnt = int(tier_counts.get(tier, 0))
        print(f"  {tier:10s}: {cnt:6,} ({cnt / len(merged) * 100:.1f}%)")
    print("\nHazard Type distribution:")
    print(merged["hazard_type"].value_counts().to_string())
    print("\nTotal NaNs:", int(merged.isna().sum().sum()))


if __name__ == "__main__":
    main()
