"""Generate Moodle deliverables: DOCX Project Report and 3-Minute PDF Presentation."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
DELIV_DIR = ROOT.parent / "deliverables"
FIG_DIR = ROOT / "reports" / "figures"
METRICS_PATH = ROOT / "reports" / "metrics.json"
COMP_PATH = ROOT / "reports" / "model_comparison.csv"

REPO_URL = "https://github.com/Anuradha-Herath/sri-lanka-disaster-severity"
DATASET_URL = f"{REPO_URL}/blob/main/data/processed/sri_lanka_disaster_weather_1990_2014.csv"
CARD_URL = f"{REPO_URL}/blob/main/DATASET_CARD.md"


def build_report(meta: dict, comp_df: pd.DataFrame) -> Path:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    # Title block
    t = doc.add_heading("CM4371 – Machine Learning & Pattern Recognition", level=2)
    t.runs[0].font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)
    doc.add_heading("Sri Lanka Disaster Relief-Severity Predictor", level=0)
    p = doc.add_paragraph()
    p.add_run("Author: ").bold = True
    p.add_run("Anuradha Herath    |    ")
    p.add_run("Date: ").bold = True
    p.add_run("January 2027    |    ")
    p.add_run("Type: ").bold = True
    p.add_run("Individual Continuous Assessment")

    # Required Links Table
    doc.add_heading("Project Links", level=2)
    ltbl = doc.add_table(rows=4, cols=2)
    ltbl.style = "Light Grid Accent 1"
    links_data = [
        ("Public GitHub Repository", REPO_URL),
        ("Published Dataset (CSV)", DATASET_URL),
        ("Dataset Card", CARD_URL),
        ("Deployment", "Local Streamlit deployment verified (python -m streamlit run app.py -> http://localhost:8501)"),
    ]
    for i, (k, v) in enumerate(links_data):
        ltbl.cell(i, 0).text = k
        ltbl.cell(i, 1).text = v

    # 1. Problem Statement
    doc.add_heading("1. Problem Statement & Sri Lankan Relevance", level=1)
    doc.add_paragraph(
        "Sri Lanka experiences recurring hydrometeorological and geophysical hazards—including floods, landslides, "
        "strong winds, droughts, gales, lightning, and cyclones—driven by its four-regime monsoon climate "
        "(Southwest Monsoon, Northeast Monsoon, and two Inter-Monsoon seasons) and distinct Wet, Intermediate, and Dry zones. "
        "During multi-district weather emergencies, the Disaster Management Centre (DMC) must rapidly prioritize limited "
        "relief resources (evacuation teams, shelter kits, dry rations). This project frames relief triage as a 3-class "
        "supervised classification problem: predicting whether an incoming hazard in a given Sri Lankan district will require "
        "Low, Moderate, or High relief response using only pre-event location, seasonality, hazard type, and atmospheric conditions."
    )

    # 2. Dataset Description
    doc.add_heading("2. Dataset Collection & Description", level=1)
    doc.add_paragraph(
        "Rather than reusing a generic pre-packaged dataset, a new ML-ready Sri Lankan dataset was compiled by merging two "
        "official public sources: (1) the UNDRR / DMC Sri Lanka DesInventar Disaster Loss & Damage archive (123,062 raw records "
        "from 1965–2014 via HDX), and (2) daily historical ERA5 weather reanalysis from the Open-Meteo Archive API queried across "
        "all 25 Sri Lankan district centroids (228,700 daily weather rows, 1989–2014)."
    )
    doc.add_paragraph(
        "Epidemics (88,411 rows) and animal attacks (10,815 rows) were excluded so the dataset focuses strictly on 10 weather- and "
        "geophysical-driven hazards (Flood, Strong Wind, Rains, Landslide, Gale, Drought, Lightning, Land Subsidence, Cutting Failure, "
        "Cyclone). The final published dataset contains 15,349 clean records x 28 columns (1990-01-01 to 2014-09-12) across all 25 "
        "districts with zero missing values. Target severity tiers were defined from post-event impact logs: High (6,187; 40.3%: "
        "deaths >= 1 or houses destroyed >= 2 or total houses >= 10 or affected >= 100), Moderate (7,728; 50.3%: injured >= 1 or "
        "total houses >= 1 or affected >= 10), and Low (1,434; 9.3%: remaining minor incidents)."
    )
    if (FIG_DIR / "eda_severity_by_hazard.png").exists():
        doc.add_picture(str(FIG_DIR / "eda_severity_by_hazard.png"), width=Inches(5.8))
    if (FIG_DIR / "eda_monsoon_and_rain.png").exists():
        doc.add_picture(str(FIG_DIR / "eda_monsoon_and_rain.png"), width=Inches(6.0))

    # 3. Preprocessing & Feature Engineering
    doc.add_heading("3. Preprocessing & Feature Engineering", level=1)
    bullets_prep = [
        "Date Normalization: Raw DesInventar dates (column 'Date (YMD)') were formatted as DD/MM/YYYY; strict parsing recovered all 1990–2014 events without month/day inversion.",
        "Zero Target Leakage: All 7 post-event impact columns (deaths, injured, houses destroyed/damaged, affected, evacuated) and calendar year were strictly excluded from input features.",
        "Backward-Looking Weather Windows: Rolling 3-day, 7-day, and 14-day cumulative rainfall, 7-day peak daily rain, 3-day max wind speed, 7-day mean temperature, and 7-day FAO evapotranspiration (ET0) were computed strictly up to event day t.",
        "Domain Features: Added rain_intensity_ratio (3d / (14d + 1)) to distinguish flash-flood bursts from prolonged monsoon saturation, moisture_balance_7d (rain_7d - ET0_7d) to capture drought deficits vs flood surpluses, and cyclical month_sin / month_cos encodings.",
        "Pipeline & Split: Stratified 80/20 train/test split (12,279 train / 3,070 test). StandardScaler for numeric features and OneHotEncoder for categorical features inside a scikit-learn Pipeline, with class_weight='balanced' to address the 9.3% Low class without leakage.",
    ]
    for b in bullets_prep:
        doc.add_paragraph(b, style="List Bullet")

    # 4. Model Selection & Hyperparameter Tuning
    doc.add_heading("4. Model Selection & Hyperparameter Tuning", level=1)
    doc.add_paragraph(
        "Two lecture baselines—Logistic Regression and a single Decision Tree (max_depth=8)—were benchmarked against three "
        "modern ensemble architectures beyond core lecture models: Tuned LightGBM (leaf-wise gradient boosted trees), Tuned CatBoost "
        "(symmetric oblivious trees with ordered boosting), and a Stacking Ensemble combining both tuned boosters with a balanced "
        "Logistic Regression meta-learner. Hyperparameters were tuned using RandomizedSearchCV with StratifiedKFold optimizing Macro-F1 "
        "so performance on the minority Low class and critical High class were weighted equally."
    )
    doc.add_paragraph(
        f"Best LightGBM parameters (5-fold CV): {meta['best_lgbm_params']}\n"
        f"Best CatBoost parameters (3-fold CV): {meta['best_catboost_params']}"
    )

    # 5. Evaluation Results & SHAP
    doc.add_heading("5. Evaluation Results & SHAP Explainability", level=1)
    tbl = doc.add_table(rows=len(comp_df) + 1, cols=len(comp_df.columns))
    tbl.style = "Light Grid Accent 1"
    headers = ["Model", "Accuracy", "Macro F1", "Weighted F1", "High-Sev Recall", "ROC-AUC (OvR)"]
    for j, h in enumerate(headers):
        tbl.cell(0, j).text = h
    for i, row in comp_df.iterrows():
        for j, val in enumerate(row):
            tbl.cell(i + 1, j).text = f"{val:.4f}" if isinstance(val, float) else str(val)

    doc.add_paragraph(
        "\nTuned LightGBM achieved the highest Macro-F1 (0.7301) and Accuracy (0.7537), outperforming Logistic Regression by "
        "+6.85 percentage points in Macro-F1 and +8.73 percentage points in High-Severity Recall (79.95%), while maintaining 80% "
        "recall on the minority Low class. The Stacking Ensemble achieved the highest ROC-AUC (0.8908) and High-Severity Recall "
        "(80.03%). Tuned LightGBM was selected for deployment because it delivers the top Macro-F1 with fast exact SHAP TreeExplainer "
        "inference."
    )
    for fig_name, w in [
        ("model_comparison.png", 5.8),
        ("confusion_matrix_best.png", 4.4),
        ("shap_summary_high_severity.png", 5.6),
    ]:
        fp = FIG_DIR / fig_name
        if fp.exists():
            doc.add_picture(str(fp), width=Inches(w))

    doc.add_paragraph(
        "SHAP analysis confirms physically meaningful Sri Lankan drivers: district_Ratnapura, hazard_type_Flood, hazard_type_Rains, "
        "longitude (capturing Sri Lanka's Wet-West vs Dry-East monsoon divide), and 3-day peak wind speed (wind_3d_max_kmh)."
    )

    # 6. Application & Deployment
    doc.add_heading("6. ML Application & Local Deployment", level=1)
    doc.add_paragraph(
        "An interactive Streamlit web application (app.py) was built and verified locally (python -m streamlit run app.py -> "
        "http://localhost:8501, health check HTTP 200 ok). Users select any of Sri Lanka's 25 districts, 10 hazard types, month "
        "(auto-mapping Sri Lankan monsoon season and agro-climatic zone), and pre-event weather sliders—or trigger 4 realistic "
        "Sri Lankan presets. The app outputs a color-coded relief severity banner, DMC operational guidance, class probabilities, "
        "and a live per-prediction SHAP bar chart explaining the exact top-10 feature drivers."
    )

    # 7. Limitations & Future Improvements
    doc.add_heading("7. Limitations & Future Improvements", level=1)
    lims = [
        "District-Centroid Weather Resolution: ERA5 weather is queried at district centroids rather than Grama Niladhari (GN) division coordinates, smoothing localized hill-country rainfall.",
        "Historical Cutoff (1990–2014): The public UNDRR HDX DesInventar export ends in September 2014; recent events (e.g., 2016/2017 floods) are not yet included.",
        "Future Work: Integrate live Sri Lanka Department of Meteorology forecasts, GN-level digital elevation/slope features for landslides, and deploy publicly on Streamlit Community Cloud.",
    ]
    for l in lims:
        doc.add_paragraph(l, style="List Bullet")

    # 8. References
    doc.add_heading("8. References", level=1)
    refs = [
        "UNDRR / DMC Sri Lanka DesInventar Dataset (HDX): https://data.humdata.org/dataset/disaster-loss-and-damage-dataset-for-sri-lanka",
        "Open-Meteo Historical Weather API (ERA5): https://open-meteo.com/en/docs/historical-weather-api",
        "Ke et al. (2017), LightGBM: A Highly Efficient Gradient Boosting Decision Tree, NeurIPS.",
        "Prokhorenkova et al. (2018), CatBoost: Unbiased Boosting with Categorical Features, NeurIPS.",
        "Lundberg & Lee (2017), A Unified Approach to Interpreting Model Predictions (SHAP), NeurIPS.",
    ]
    for r in refs:
        doc.add_paragraph(r, style="List Bullet")

    out_path = DELIV_DIR / "CM4371_Project_Report.docx"
    doc.save(out_path)
    return out_path


def _new_slide(title: str, subtitle: str = "", page_num: int = 1):
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.patch.set_facecolor("#F8FAFC")
    # Header bar
    ax_h = fig.add_axes([0, 0.86, 1, 0.14])
    ax_h.set_facecolor("#1E3A5F")
    ax_h.set_xticks([])
    ax_h.set_yticks([])
    for s in ax_h.spines.values():
        s.set_visible(False)
    ax_h.text(0.03, 0.58, title, color="white", fontsize=22, fontweight="bold", va="center")
    if subtitle:
        ax_h.text(0.03, 0.20, subtitle, color="#CBD5E1", fontsize=12, va="center")
    ax_h.text(0.97, 0.50, f"CM4371  |  {page_num}/6", color="#94A3B8", fontsize=11, ha="right", va="center")
    return fig


def _add_bullets(fig, rect, bullets: list[str], fontsize: int = 13.5, heading: str = ""):
    ax = fig.add_axes(rect)
    ax.set_facecolor("#F8FAFC")
    ax.axis("off")
    y = 0.96
    if heading:
        ax.text(0.0, y, heading, fontsize=fontsize + 2, fontweight="bold", color="#1E3A5F", va="top")
        y -= 0.11
    for b in bullets:
        ax.text(0.0, y, f"•  {b}", fontsize=fontsize, color="#1E293B", va="top", wrap=True)
        # Estimate vertical spacing from line count
        n_lines = max(1, (len(b) // 52) + 1)
        y -= 0.065 * n_lines + 0.045


def _add_image(fig, rect, img_path: Path):
    ax = fig.add_axes(rect)
    ax.axis("off")
    if img_path.exists():
        ax.imshow(mpimg.imread(img_path))


def build_slides(comp_df: pd.DataFrame) -> Path:
    out_path = DELIV_DIR / "CM4371_3Min_Presentation.pdf"
    with PdfPages(out_path) as pdf:
        # Slide 1: Title & Problem
        fig = _new_slide(
            "Sri Lanka Disaster Relief-Severity Predictor",
            "CM4371 Individual ML Project  •  Anuradha Herath  •  January 2027",
            1,
        )
        _add_bullets(
            fig,
            [0.04, 0.10, 0.92, 0.72],
            [
                "Sri Lankan Context: Floods, landslides, cyclones, gales, and droughts hit all 25 districts across 4 monsoon regimes (SW, NE, Inter-Monsoon 1 & 2).",
                "Operational Problem: During multi-district emergencies, the Disaster Management Centre (DMC) must rapidly triage limited relief resources.",
                "ML Objective: Predict Relief Severity Tier (Low / Moderate / High) from district, monsoon seasonality, hazard type, and pre-event weather—with zero target leakage.",
                "End-to-End Contribution: Self-compiled public Sri Lankan dataset (15,349 events), Tuned LightGBM/CatBoost/Stacking models, SHAP explainability, and a live local Streamlit app.",
            ],
            fontsize=15.5,
            heading="Problem Statement & Relevance to Sri Lanka  [0:00 – 0:20]",
        )
        pdf.savefig(fig, dpi=180)
        plt.close(fig)

        # Slide 2: Dataset
        fig = _new_slide(
            "Self-Compiled Sri Lankan Dataset (1990–2014)",
            "UNDRR / DMC DesInventar Sri Lanka  +  Open-Meteo ERA5 Historical Weather",
            2,
        )
        _add_bullets(
            fig,
            [0.03, 0.10, 0.44, 0.72],
            [
                "123,062 raw DesInventar records -> filtered to 15,349 weather & geophysical disasters (10 hazards, 25 districts, 0 NaNs).",
                "Enriched with 228,700 daily ERA5 weather rows: 3d/7d/14d cumulative rain, peak daily rain, 3d max wind, temp & ET0.",
                "Engineered Sri Lankan features: Monsoon Season, Agro-Climatic Zone (Wet/Intermediate/Dry), Rain Intensity Ratio, 7-Day Moisture Balance.",
                "3 Relief Tiers: Low (9.3%), Moderate (50.3%), High (40.3%). Impact columns strictly excluded from inputs.",
            ],
            fontsize=12.5,
            heading="Dataset Highlights  [0:20 – 0:50]",
        )
        _add_image(fig, [0.49, 0.08, 0.49, 0.74], FIG_DIR / "eda_severity_by_hazard.png")
        pdf.savefig(fig, dpi=180)
        plt.close(fig)

        # Slide 3: Methodology & Model Comparison
        fig = _new_slide(
            "Methodology & Model Comparison",
            "Baselines (Logistic Regression, Decision Tree) vs Tuned LightGBM, CatBoost & Stacking",
            3,
        )
        _add_bullets(
            fig,
            [0.03, 0.10, 0.40, 0.72],
            [
                "80/20 Stratified split (12,279 train / 3,070 test); excluded calendar year for future generalization.",
                "Handled 9.3% Low-class imbalance via balanced class weights inside sklearn Pipelines (zero leakage).",
                "Tuned LightGBM & CatBoost via StratifiedKFold RandomizedSearchCV optimizing Macro-F1.",
                "All 3 complex models beat both baselines by +3.4 to +6.9 pp Macro-F1 and +8.7 pp High-Severity Recall.",
            ],
            fontsize=12.5,
            heading="Modeling Strategy  [0:50 – 1:25]",
        )
        _add_image(fig, [0.45, 0.08, 0.53, 0.74], FIG_DIR / "model_comparison.png")
        pdf.savefig(fig, dpi=180)
        plt.close(fig)

        # Slide 4: Evaluation & SHAP
        fig = _new_slide(
            "Winning Model Results & SHAP Explainability",
            "Selected: Tuned LightGBM  •  Macro-F1: 0.730  •  High-Severity Recall: 80.0%  •  ROC-AUC: 0.890",
            4,
        )
        _add_image(fig, [0.03, 0.10, 0.43, 0.72], FIG_DIR / "confusion_matrix_best.png")
        _add_image(fig, [0.48, 0.10, 0.50, 0.72], FIG_DIR / "shap_summary_high_severity.png")
        pdf.savefig(fig, dpi=180)
        plt.close(fig)

        # Slide 5: Live Application Demo
        fig = _new_slide(
            "Deployed ML Application (Live Demo)",
            "Interactive Streamlit App with Live Per-Prediction SHAP Explanations  [1:55 – 2:45]",
            5,
        )
        _add_bullets(
            fig,
            [0.04, 0.12, 0.92, 0.70],
            [
                "Local Deployment: python -m streamlit run app.py  ->  http://localhost:8501 (verified HTTP 200 ok).",
                "4 Sri Lankan Demo Presets: Ratnapura SW-Monsoon Flood (87.2% High), Batticaloa NE-Monsoon Cyclone (95.8% High), Anuradhapura Drought (87.1% High), Kandy Wind Gust (94.5% Moderate).",
                "Interactive Controls: All 25 districts, 10 hazards, month (auto-detects Monsoon & Climate Zone), and 8 pre-event weather sliders.",
                "Actionable Output: Color-coded Relief Tier banner, DMC operational guidance, class probabilities, and a live SHAP bar chart showing why the model predicted that tier.",
            ],
            fontsize=15.0,
            heading="Switch to Live Browser Demo on localhost:8501",
        )
        pdf.savefig(fig, dpi=180)
        plt.close(fig)

        # Slide 6: Limitations, Future Work & Links
        fig = _new_slide(
            "Limitations, Future Work & Public Links",
            "Reproducible, Open-Source & Ready for Extension  [2:45 – 3:00]",
            6,
        )
        _add_bullets(
            fig,
            [0.04, 0.10, 0.92, 0.72],
            [
                "Limitations: District-centroid ERA5 weather smooths localized hill-country rainfall; public HDX DesInventar archive ends in Sept 2014.",
                "Future Work: Connect live Dept. of Meteorology forecast feeds, add GN-division elevation/slope features for landslides, and publish on Streamlit Community Cloud.",
                f"Public GitHub Repo: {REPO_URL}",
                f"Published Dataset & Data Card: {CARD_URL}",
            ],
            fontsize=14.0,
            heading="Summary & Links",
        )
        pdf.savefig(fig, dpi=180)
        plt.close(fig)

    return out_path


def main() -> None:
    DELIV_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    comp_df = pd.read_csv(COMP_PATH)

    report_path = build_report(meta, comp_df)
    slides_path = build_slides(comp_df)

    assert report_path.exists() and report_path.stat().st_size > 50_000, "Report generation failed"
    assert slides_path.exists() and slides_path.stat().st_size > 100_000, "Slides generation failed"
    print(f"Generated Report : {report_path} ({report_path.stat().st_size:,} bytes)")
    print(f"Generated Slides : {slides_path} ({slides_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
