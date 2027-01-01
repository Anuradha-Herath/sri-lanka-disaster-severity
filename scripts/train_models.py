"""Train & evaluate Baseline vs Tuned LightGBM, CatBoost, and Stacking models + SHAP."""

import json
from pathlib import Path
import sys
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.features import (  # noqa: E402
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    CLASS_LABELS,
    DISTRICT_INFO,
    NUMERIC_FEATURES,
    add_features,
    get_monsoon_season,
)

DATA_CSV = ROOT / "data" / "processed" / "sri_lanka_disaster_weather_1990_2014.csv"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def evaluate_model(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    if y_pred.ndim > 1:
        y_pred = y_pred.ravel()
    y_prob = model.predict_proba(X_test)
    recalls = recall_score(y_test, y_pred, average=None, labels=[0, 1, 2])
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        "high_severity_recall": round(float(recalls[2]), 4),
        "roc_auc_ovr_macro": round(float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")), 4),
    }


def save_comparison_plot(res_df: pd.DataFrame) -> None:
    melted = res_df.melt(
        id_vars="model",
        value_vars=["accuracy", "f1_macro", "high_severity_recall", "roc_auc_ovr_macro"],
        var_name="Metric",
        value_name="Score",
    )
    metric_labels = {
        "accuracy": "Accuracy",
        "f1_macro": "Macro F1",
        "high_severity_recall": "High-Severity Recall",
        "roc_auc_ovr_macro": "ROC-AUC (OvR)",
    }
    melted["Metric"] = melted["Metric"].map(metric_labels)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.barplot(data=melted, x="model", y="Score", hue="Metric", ax=ax, palette="Set2")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Model Performance Comparison: Baselines vs Complex Ensembles", fontsize=12, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Test Score")
    ax.tick_params(axis="x", rotation=12)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=180)
    plt.close(fig)


def save_confusion_matrix(y_test: pd.Series, y_pred: np.ndarray, title: str) -> None:
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {title}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Severity Tier")
    ax.set_ylabel("Actual Severity Tier")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix_best.png", dpi=180)
    plt.close(fig)


def save_shap_plots(lgbm_pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> list[dict]:
    # Stratified 500-row sample for fast, representative SHAP plots
    sample_idx, _ = train_test_split(
        np.arange(len(X_test)),
        train_size=min(500, len(X_test)),
        stratify=y_test,
        random_state=42,
    )
    X_sample_raw = X_test.iloc[sample_idx]
    pre = lgbm_pipe.named_steps["prep"]
    clf = lgbm_pipe.named_steps["clf"]
    X_trans = pre.transform(X_sample_raw)
    feat_names = [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]
    X_trans_df = pd.DataFrame(X_trans, columns=feat_names)

    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_trans_df)

    # Handle both shap formats: list of 3 arrays (n, f) OR 3D array (n, f, 3)
    if isinstance(sv, list):
        sv_high = sv[2]
        mean_abs = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
    else:
        sv_high = sv[:, :, 2]
        mean_abs = np.abs(sv).mean(axis=(0, 2))

    # 1. SHAP Beeswarm for High-Severity class
    plt.figure(figsize=(9, 6))
    shap.summary_plot(sv_high, X_trans_df, max_display=15, show=False)
    plt.title("SHAP Summary — Drivers of High-Severity Disasters", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary_high_severity.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 2. Global mean |SHAP| bar plot across all 3 classes
    imp = pd.Series(mean_abs, index=feat_names).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    imp.iloc[::-1].plot(kind="barh", color="#1E88E5", ax=ax)
    ax.set_title("Top 15 Global Feature Drivers (Mean |SHAP| Across Classes)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Mean |SHAP value|")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "shap_feature_importance.png", dpi=180)
    plt.close(fig)

    return [{"feature": k, "mean_abs_shap": round(float(v), 4)} for k, v in imp.head(10).items()]


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = pd.read_csv(DATA_CSV)
    df = add_features(df)
    X = df[ALL_FEATURES].copy()
    y = df["severity_code"].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,} | Features: {len(ALL_FEATURES)}")

    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    results = []
    fitted_models = {}

    # 1. Baseline 1: Logistic Regression
    print("Training Baseline 1: Logistic Regression...")
    lr_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    lr_pipe.fit(X_train, y_train)
    results.append(evaluate_model("Logistic Regression (Baseline)", lr_pipe, X_test, y_test))
    fitted_models["Logistic Regression (Baseline)"] = lr_pipe

    # 2. Baseline 2: Single Decision Tree
    print("Training Baseline 2: Decision Tree...")
    dt_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, class_weight="balanced", random_state=42)),
    ])
    dt_pipe.fit(X_train, y_train)
    results.append(evaluate_model("Decision Tree (Baseline)", dt_pipe, X_test, y_test))
    fitted_models["Decision Tree (Baseline)"] = dt_pipe

    # 3. Complex Model 1: Tuned LightGBM
    print("Tuning Complex Model 1: LightGBM (RandomizedSearchCV, 5-fold StratifiedKFold)...")
    lgbm_base = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LGBMClassifier(
            objective="multiclass",
            num_class=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )),
    ])
    lgbm_params = {
        "clf__n_estimators": [200, 350, 500],
        "clf__learning_rate": [0.03, 0.05, 0.08],
        "clf__num_leaves": [31, 63, 95],
        "clf__max_depth": [-1, 8, 12],
        "clf__min_child_samples": [15, 30, 50],
        "clf__subsample": [0.8, 1.0],
        "clf__colsample_bytree": [0.7, 0.9, 1.0],
    }
    lgbm_search = RandomizedSearchCV(
        lgbm_base,
        lgbm_params,
        n_iter=12,
        cv=skf5,
        scoring="f1_macro",
        random_state=42,
        n_jobs=-1,
    )
    lgbm_search.fit(X_train, y_train)
    best_lgbm = lgbm_search.best_estimator_
    results.append(evaluate_model("Tuned LightGBM", best_lgbm, X_test, y_test))
    fitted_models["Tuned LightGBM"] = best_lgbm
    print("  Best LightGBM CV Macro-F1:", round(lgbm_search.best_score_, 4), "| params:", lgbm_search.best_params_)

    # 4. Complex Model 2: Tuned CatBoost
    print("Tuning Complex Model 2: CatBoost (RandomizedSearchCV, 3-fold StratifiedKFold)...")
    cb_base = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", CatBoostClassifier(
            loss_function="MultiClass",
            auto_class_weights="Balanced",
            random_seed=42,
            verbose=0,
            thread_count=-1,
        )),
    ])
    cb_params = {
        "clf__iterations": [300, 500],
        "clf__depth": [5, 7, 8],
        "clf__learning_rate": [0.05, 0.1],
        "clf__l2_leaf_reg": [3, 6],
    }
    cb_search = RandomizedSearchCV(
        cb_base,
        cb_params,
        n_iter=6,
        cv=skf3,
        scoring="f1_macro",
        random_state=42,
        n_jobs=1,
    )
    cb_search.fit(X_train, y_train)
    best_cb = cb_search.best_estimator_
    results.append(evaluate_model("Tuned CatBoost", best_cb, X_test, y_test))
    fitted_models["Tuned CatBoost"] = best_cb
    print("  Best CatBoost CV Macro-F1:", round(cb_search.best_score_, 4), "| params:", cb_search.best_params_)

    # 5. Complex Model 3: Stacking Ensemble (Tuned LightGBM + Tuned CatBoost)
    print("Training Complex Model 3: Stacking Ensemble (LightGBM + CatBoost)...")
    lgbm_est = LGBMClassifier(**best_lgbm.named_steps["clf"].get_params())
    cb_est = CatBoostClassifier(**best_cb.named_steps["clf"].get_params())
    stack_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", StackingClassifier(
            estimators=[("lgbm", lgbm_est), ("catboost", cb_est)],
            final_estimator=LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            cv=5,
            stack_method="predict_proba",
            n_jobs=-1,
        )),
    ])
    stack_pipe.fit(X_train, y_train)
    results.append(evaluate_model("Stacking Ensemble (LGBM+CB)", stack_pipe, X_test, y_test))
    fitted_models["Stacking Ensemble (LGBM+CB)"] = stack_pipe

    res_df = pd.DataFrame(results)
    res_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    print("\n=== MODEL COMPARISON (TEST SET) ===")
    print(res_df.to_string(index=False))

    # Pick best among the 3 complex models by Macro-F1
    complex_names = ["Tuned LightGBM", "Tuned CatBoost", "Stacking Ensemble (LGBM+CB)"]
    complex_df = res_df[res_df["model"].isin(complex_names)]
    winner_name = complex_df.sort_values("f1_macro", ascending=False).iloc[0]["model"]
    winner_model = fitted_models[winner_name]
    y_pred_win = winner_model.predict(X_test)
    if y_pred_win.ndim > 1:
        y_pred_win = y_pred_win.ravel()

    print(f"\nWinner: {winner_name}")
    print(classification_report(y_test, y_pred_win, target_names=CLASS_LABELS))

    # Save figures & SHAP
    save_comparison_plot(res_df)
    save_confusion_matrix(y_test, y_pred_win, winner_name)
    print("Generating SHAP explanations...")
    top_shap = save_shap_plots(best_lgbm, X_test, y_test)
    print("Top 5 Global SHAP Drivers:", top_shap[:5])

    # Persist models & metadata
    joblib.dump(winner_model, MODELS_DIR / "best_model.joblib", compress=3)
    joblib.dump(best_lgbm, MODELS_DIR / "lgbm_pipeline.joblib", compress=3)

    meta = {
        "winner_model": winner_name,
        "class_labels": CLASS_LABELS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "districts": sorted(df["district"].unique().tolist()),
        "hazards": sorted(df["hazard_type"].unique().tolist()),
        "best_lgbm_params": lgbm_search.best_params_,
        "best_catboost_params": cb_search.best_params_,
        "test_results": results,
        "top_shap_features": top_shap,
        "winner_classification_report": classification_report(
            y_test, y_pred_win, target_names=CLASS_LABELS, output_dict=True
        ),
    }
    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(MODELS_DIR / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Self-check: reload saved model & run synthetic Ratnapura Flood prediction
    reloaded = joblib.load(MODELS_DIR / "best_model.joblib")
    d_info = DISTRICT_INFO["Ratnapura"]
    sample = pd.DataFrame([{
        "district": "Ratnapura",
        "province": d_info["province"],
        "climate_zone": d_info["climate_zone"],
        "monsoon_season": get_monsoon_season(5),
        "hazard_type": "Flood",
        "month": 5,
        "day_of_year": 140,
        "latitude": d_info["latitude"],
        "longitude": d_info["longitude"],
        "rain_event_day_mm": 65.0,
        "rain_3d_sum_mm": 150.0,
        "rain_7d_sum_mm": 220.0,
        "rain_14d_sum_mm": 310.0,
        "rain_7d_max_daily_mm": 75.0,
        "wind_3d_max_kmh": 28.0,
        "temp_7d_mean_c": 26.5,
        "et0_7d_sum_mm": 22.0,
    }])
    sample = add_features(sample)[ALL_FEATURES]
    probs = reloaded.predict_proba(sample)
    assert probs.shape == (1, 3), f"Unexpected probs shape: {probs.shape}"
    assert abs(float(probs.sum()) - 1.0) < 1e-5, f"Probabilities do not sum to 1: {probs}"
    pred_idx = int(np.argmax(probs[0]))
    print(
        f"\nSelf-check passed (Ratnapura Flood, 220mm 7d rain) -> "
        f"{CLASS_LABELS[pred_idx]} | probs={np.round(probs[0], 3).tolist()}"
    )
    print(
        f"Saved models: best_model.joblib ({(MODELS_DIR / 'best_model.joblib').stat().st_size:,} bytes), "
        f"lgbm_pipeline.joblib ({(MODELS_DIR / 'lgbm_pipeline.joblib').stat().st_size:,} bytes)"
    )


if __name__ == "__main__":
    main()
