"""Exploratory Data Analysis for the Sri Lanka Disaster & Weather dataset."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "processed" / "sri_lanka_disaster_weather_1990_2014.csv"
FIG_DIR = ROOT / "reports" / "figures"

TIER_ORDER = ["Low", "Moderate", "High"]
TIER_COLORS = {"Low": "#4CAF50", "Moderate": "#FF9800", "High": "#E53935"}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_CSV)
    sns.set_theme(style="whitegrid")

    # 1. Severity distribution by hazard type
    ct = pd.crosstab(df["hazard_type"], df["severity_tier"])[TIER_ORDER]
    ct = ct.loc[ct.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ct.plot(
        kind="barh",
        stacked=True,
        color=[TIER_COLORS[t] for t in TIER_ORDER],
        ax=ax,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_title("Sri Lanka Disasters (1990–2014): Relief Severity by Hazard Type", fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of Recorded Events")
    ax.set_ylabel("Hazard Type")
    ax.legend(title="Severity Tier", loc="lower right")
    plt.tight_layout()
    p1 = FIG_DIR / "eda_severity_by_hazard.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    # 2. Monsoon season counts & 7-day rainfall distribution by severity tier
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    season_order = ["SW_Monsoon", "NE_Monsoon", "Inter_Monsoon_1", "Inter_Monsoon_2"]
    sns.countplot(
        data=df,
        x="monsoon_season",
        hue="severity_tier",
        order=season_order,
        hue_order=TIER_ORDER,
        palette=TIER_COLORS,
        ax=axes[0],
    )
    axes[0].set_title("Events by Sri Lankan Monsoon Season", fontweight="bold")
    axes[0].set_xlabel("Monsoon Season")
    axes[0].set_ylabel("Event Count")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(title="Severity Tier")

    plot_df = df.copy()
    plot_df["rain_7d_plus1"] = plot_df["rain_7d_sum_mm"] + 1.0
    sns.boxplot(
        data=plot_df,
        x="severity_tier",
        y="rain_7d_plus1",
        order=TIER_ORDER,
        hue="severity_tier",
        hue_order=TIER_ORDER,
        palette=TIER_COLORS,
        legend=False,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_yscale("log")
    axes[1].set_title("7-Day Pre-Event Rainfall by Severity Tier", fontweight="bold")
    axes[1].set_xlabel("Severity Tier")
    axes[1].set_ylabel("7-Day Cumulative Rainfall + 1 (mm, log scale)")
    plt.tight_layout()
    p2 = FIG_DIR / "eda_monsoon_and_rain.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)

    # Print concise EDA summary
    print("=== EDA SUMMARY ===")
    print(f"Saved: {p1.name}, {p2.name}")
    high_rate = (
        df.assign(is_high=(df["severity_tier"] == "High").astype(int))
        .groupby("hazard_type")["is_high"]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
    )
    print("\nTop 5 Hazards by High-Severity Rate:")
    for hz, row in high_rate.head(5).iterrows():
        print(f"  {hz:18s}: {row['mean']*100:5.1f}% High (n={int(row['count']):,})")

    print("\nTop 5 Districts by High-Severity Event Count:")
    top_d = df[df["severity_tier"] == "High"]["district"].value_counts().head(5)
    for d, cnt in top_d.items():
        print(f"  {d:15s}: {cnt:,}")

    print("\nMedian 7-Day Rainfall (mm) by Severity Tier:")
    med = df.groupby("severity_tier")["rain_7d_sum_mm"].median().reindex(TIER_ORDER)
    for tier, val in med.items():
        print(f"  {tier:10s}: {val:.1f} mm")


if __name__ == "__main__":
    main()
