"""Interactive Streamlit app for Sri Lanka Disaster Relief-Severity Prediction."""

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.features import (
    ALL_FEATURES,
    CLASS_LABELS,
    DISTRICT_INFO,
    add_features,
    get_monsoon_season,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
META_PATH = ROOT / "models" / "model_meta.json"
COMP_PATH = ROOT / "reports" / "model_comparison.csv"
FIG_DIR = ROOT / "reports" / "figures"

PRESETS = {
    "Ratnapura Flood (SW Monsoon)": {
        "district": "Ratnapura",
        "hazard_type": "Flood",
        "month": 5,
        "rain_event_day_mm": 65.0,
        "rain_3d_sum_mm": 150.0,
        "rain_7d_sum_mm": 220.0,
        "rain_14d_sum_mm": 310.0,
        "rain_7d_max_daily_mm": 75.0,
        "wind_3d_max_kmh": 28.0,
        "temp_7d_mean_c": 26.5,
        "et0_7d_sum_mm": 22.0,
    },
    "Batticaloa Cyclone (NE Monsoon)": {
        "district": "Batticaloa",
        "hazard_type": "Cyclone",
        "month": 12,
        "rain_event_day_mm": 70.0,
        "rain_3d_sum_mm": 130.0,
        "rain_7d_sum_mm": 185.0,
        "rain_14d_sum_mm": 240.0,
        "rain_7d_max_daily_mm": 70.0,
        "wind_3d_max_kmh": 62.0,
        "temp_7d_mean_c": 26.0,
        "et0_7d_sum_mm": 20.0,
    },
    "Anuradhapura Drought (Dry Zone)": {
        "district": "Anuradhapura",
        "hazard_type": "Drought",
        "month": 8,
        "rain_event_day_mm": 0.0,
        "rain_3d_sum_mm": 0.0,
        "rain_7d_sum_mm": 0.0,
        "rain_14d_sum_mm": 2.0,
        "rain_7d_max_daily_mm": 0.0,
        "wind_3d_max_kmh": 18.0,
        "temp_7d_mean_c": 31.5,
        "et0_7d_sum_mm": 38.0,
    },
    "Kandy Minor Wind Gust": {
        "district": "Kandy",
        "hazard_type": "Strong Wind",
        "month": 3,
        "rain_event_day_mm": 2.0,
        "rain_3d_sum_mm": 4.0,
        "rain_7d_sum_mm": 12.0,
        "rain_14d_sum_mm": 25.0,
        "rain_7d_max_daily_mm": 5.0,
        "wind_3d_max_kmh": 24.0,
        "temp_7d_mean_c": 24.5,
        "et0_7d_sum_mm": 25.0,
    },
}

SEVERITY_GUIDANCE = {
    "Low": (
        "#2E7D32",
        "Low Relief Demand (Minor Incident)",
        "Standard local Divisional Secretariat (DS) monitoring; no large-scale relief dispatch expected.",
    ),
    "Moderate": (
        "#EF6C00",
        "Moderate Relief Demand (Localised Response)",
        "Stage district DMC response teams, prepare local dry-ration/shelter kits, and issue GN-level advisories.",
    ),
    "High": (
        "#C62828",
        "High Relief Demand (Emergency Response)",
        "Immediate multi-agency DMC activation, evacuation readiness, emergency shelter deployment, and tri-forces coordination.",
    ),
}


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(model.named_steps["clf"])
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    comp_df = pd.read_csv(COMP_PATH)
    return model, explainer, meta, comp_df


@st.cache_resource
def get_cached_artifacts():
    return load_artifacts()


def build_feature_row(raw: dict) -> pd.DataFrame:
    d_info = DISTRICT_INFO[raw["district"]]
    month = int(raw["month"])
    row = {
        "district": raw["district"],
        "province": d_info["province"],
        "climate_zone": d_info["climate_zone"],
        "monsoon_season": get_monsoon_season(month),
        "hazard_type": raw["hazard_type"],
        "month": month,
        "day_of_year": (month - 1) * 30 + 15,
        "latitude": d_info["latitude"],
        "longitude": d_info["longitude"],
        "rain_event_day_mm": float(raw["rain_event_day_mm"]),
        "rain_3d_sum_mm": float(raw["rain_3d_sum_mm"]),
        "rain_7d_sum_mm": float(raw["rain_7d_sum_mm"]),
        "rain_14d_sum_mm": float(raw["rain_14d_sum_mm"]),
        "rain_7d_max_daily_mm": float(raw["rain_7d_max_daily_mm"]),
        "wind_3d_max_kmh": float(raw["wind_3d_max_kmh"]),
        "temp_7d_mean_c": float(raw["temp_7d_mean_c"]),
        "et0_7d_sum_mm": float(raw["et0_7d_sum_mm"]),
    }
    df = add_features(pd.DataFrame([row]))
    return df[ALL_FEATURES]


def predict_with_shap(raw: dict, model, explainer) -> dict:
    X = build_feature_row(raw)
    probs = model.predict_proba(X)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_LABELS[pred_idx]

    prep = model.named_steps["prep"]
    X_trans = prep.transform(X)
    feat_names = [n.replace("num__", "").replace("cat__", "") for n in prep.get_feature_names_out()]

    sv = explainer.shap_values(X_trans)
    if isinstance(sv, list):
        class_sv = sv[pred_idx][0]
    else:
        class_sv = sv[0, :, pred_idx]

    shap_df = (
        pd.DataFrame({"feature": feat_names, "shap_value": class_sv})
        .assign(abs_val=lambda d: d["shap_value"].abs())
        .sort_values("abs_val", ascending=False)
        .head(10)
        .drop(columns=["abs_val"])
    )
    return {
        "pred_idx": pred_idx,
        "pred_label": pred_label,
        "probs": {CLASS_LABELS[i]: float(probs[i]) for i in range(3)},
        "features": X.iloc[0].to_dict(),
        "shap_top10": shap_df,
    }


def apply_preset(preset_name: str) -> None:
    for k, v in PRESETS[preset_name].items():
        st.session_state[k] = v


def main() -> None:
    st.set_page_config(
        page_title="Sri Lanka Disaster Relief-Severity Predictor",
        page_icon="🇱🇰",
        layout="wide",
    )
    model, explainer, meta, comp_df = get_cached_artifacts()

    # Initialize session_state with default preset on first load
    default_preset = PRESETS["Ratnapura Flood (SW Monsoon)"]
    for k, v in default_preset.items():
        if k not in st.session_state:
            st.session_state[k] = v

    st.title("🇱🇰 Sri Lanka Disaster Relief-Severity Predictor")
    st.caption(
        f"CM4371 ML Project • UNDRR/DMC DesInventar (1990–2014) + Open-Meteo ERA5 • "
        f"Model: **{meta['winner_model']}** (Macro-F1: **0.730**, High-Severity Recall: **80.0%**, ROC-AUC: **0.890**)"
    )

    with st.sidebar:
        st.header("Quick Demo Scenarios")
        for pname in PRESETS:
            if st.button(pname, use_container_width=True):
                apply_preset(pname)

        st.divider()
        st.header("Event & Pre-Event Weather")
        district = st.selectbox("District", meta["districts"], key="district")
        d_info = DISTRICT_INFO[district]
        st.caption(f"Province: **{d_info['province']}** | Climate Zone: **{d_info['climate_zone']}**")

        hazard_type = st.selectbox("Hazard Type", meta["hazards"], key="hazard_type")
        month = st.slider("Month", 1, 12, key="month")
        st.caption(f"Sri Lankan Monsoon: **{get_monsoon_season(month)}**")

        rain_event_day_mm = st.slider("Event-Day Rainfall (mm)", 0.0, 200.0, step=1.0, key="rain_event_day_mm")
        rain_3d_sum_mm = st.slider("3-Day Cumulative Rainfall (mm)", 0.0, 400.0, step=2.0, key="rain_3d_sum_mm")
        rain_7d_sum_mm = st.slider("7-Day Cumulative Rainfall (mm)", 0.0, 600.0, step=5.0, key="rain_7d_sum_mm")
        rain_14d_sum_mm = st.slider("14-Day Cumulative Rainfall (mm)", 0.0, 800.0, step=5.0, key="rain_14d_sum_mm")
        rain_7d_max_daily_mm = st.slider("Peak Daily Rain in Last 7 Days (mm)", 0.0, 250.0, step=1.0, key="rain_7d_max_daily_mm")
        wind_3d_max_kmh = st.slider("3-Day Max Wind Speed (km/h)", 0.0, 100.0, step=1.0, key="wind_3d_max_kmh")
        temp_7d_mean_c = st.slider("7-Day Mean Temperature (°C)", 12.0, 36.0, step=0.5, key="temp_7d_mean_c")
        et0_7d_sum_mm = st.slider("7-Day Evapotranspiration ET0 (mm)", 5.0, 55.0, step=1.0, key="et0_7d_sum_mm")

    raw_input = {
        "district": district,
        "hazard_type": hazard_type,
        "month": month,
        "rain_event_day_mm": rain_event_day_mm,
        "rain_3d_sum_mm": rain_3d_sum_mm,
        "rain_7d_sum_mm": rain_7d_sum_mm,
        "rain_14d_sum_mm": rain_14d_sum_mm,
        "rain_7d_max_daily_mm": rain_7d_max_daily_mm,
        "wind_3d_max_kmh": wind_3d_max_kmh,
        "temp_7d_mean_c": temp_7d_mean_c,
        "et0_7d_sum_mm": et0_7d_sum_mm,
    }
    res = predict_with_shap(raw_input, model, explainer)

    tab1, tab2 = st.tabs(["Live Prediction & SHAP Explanation", "Model Evaluation & Dataset Insights"])

    with tab1:
        color, title, guidance = SEVERITY_GUIDANCE[res["pred_label"]]
        st.markdown(
            f"""
            <div style="padding:16px 20px; border-radius:10px; background-color:{color}; color:white; margin-bottom:16px;">
                <h2 style="margin:0; color:white;">Predicted Tier: {title}</h2>
                <p style="margin:6px 0 0 0; font-size:15px;">{guidance}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Low Severity Probability", f"{res['probs']['Low'] * 100:.1f}%")
        c2.metric("Moderate Severity Probability", f"{res['probs']['Moderate'] * 100:.1f}%")
        c3.metric("High Severity Probability", f"{res['probs']['High'] * 100:.1f}%")

        col_left, col_right = st.columns([1, 1.4])
        with col_left:
            st.subheader("Class Probability Breakdown")
            prob_df = pd.DataFrame({
                "Tier": CLASS_LABELS,
                "Probability": [res["probs"][t] for t in CLASS_LABELS],
            })
            fig_p, ax_p = plt.subplots(figsize=(5, 3.2))
            bars = ax_p.barh(prob_df["Tier"], prob_df["Probability"], color=["#4CAF50", "#FF9800", "#E53935"])
            ax_p.set_xlim(0, 1.0)
            ax_p.set_xlabel("Predicted Probability")
            for bar, val in zip(bars, prob_df["Probability"]):
                ax_p.text(min(val + 0.02, 0.88), bar.get_y() + bar.get_height() / 2, f"{val*100:.1f}%", va="center")
            plt.tight_layout()
            st.pyplot(fig_p)
            plt.close(fig_p)

        with col_right:
            st.subheader(f"Why '{res['pred_label']}'? (Live SHAP Feature Drivers)")
            sdf = res["shap_top10"].iloc[::-1]
            fig_s, ax_s = plt.subplots(figsize=(6.8, 3.8))
            colors = ["#E53935" if v > 0 else "#1E88E5" for v in sdf["shap_value"]]
            ax_s.barh(sdf["feature"], sdf["shap_value"], color=colors)
            ax_s.axvline(0, color="black", linewidth=0.8)
            ax_s.set_xlabel(f"SHAP Value (impact on '{res['pred_label']}' log-odds)")
            plt.tight_layout()
            st.pyplot(fig_s)
            plt.close(fig_s)
            st.caption("Red bars push the prediction toward this severity tier; blue bars push away from it.")

        with st.expander("View Computed Domain & Engineered Features"):
            fdict = res["features"]
            st.json({
                "district": fdict["district"],
                "province": fdict["province"],
                "climate_zone": fdict["climate_zone"],
                "monsoon_season": fdict["monsoon_season"],
                "rain_intensity_ratio (3d / 14d)": round(fdict["rain_intensity_ratio"], 3),
                "moisture_balance_7d (rain_7d - ET0_7d)": round(fdict["moisture_balance_7d"], 2),
            })

    with tab2:
        st.subheader("Test-Set Model Comparison (Baselines vs Complex Models)")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        g1, g2 = st.columns(2)
        if (FIG_DIR / "model_comparison.png").exists():
            g1.image(str(FIG_DIR / "model_comparison.png"), caption="Model Comparison Across Key Metrics")
        if (FIG_DIR / "confusion_matrix_best.png").exists():
            g2.image(str(FIG_DIR / "confusion_matrix_best.png"), caption="Confusion Matrix — Tuned LightGBM")

        g3, g4 = st.columns(2)
        if (FIG_DIR / "shap_summary_high_severity.png").exists():
            g3.image(str(FIG_DIR / "shap_summary_high_severity.png"), caption="Global SHAP Summary (High Severity)")
        if (FIG_DIR / "eda_severity_by_hazard.png").exists():
            g4.image(str(FIG_DIR / "eda_severity_by_hazard.png"), caption="Historical Relief Severity by Sri Lankan Hazard")


if __name__ == "__main__":
    main()
