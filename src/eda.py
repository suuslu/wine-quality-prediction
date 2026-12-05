"""
Exploratory Data Analysis (EDA) for the UCI Wine Quality Dataset.

Aligned with the team's shared methodology (src/decision_tree.py and
src/random_forest.py) and color palette (src/quality_distribution.py):
  - Loads original CSV files from data/ without modifying them.
  - Removes exact duplicate rows (240 in red wine, 937 in white wine).
  - Computes descriptive statistics, skewness, IQR outlier summaries, quality
    class distributions, feature-target correlations, and inter-feature
    multicollinearity pairs.
  - Exports all summary tables as CSV files to results/tables/.
  - Generates Matplotlib figures (quality distributions, feature histograms,
    standardized outlier boxplots, correlation heatmaps, and feature-vs-quality
    boxplots) and saves them to results/figures/.

Usage (from any directory):
    python src/eda.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Paths & Styling Configuration (matches decision_tree.py & quality_distribution.py)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "results" / "figures"
TABLES_DIR = ROOT / "results" / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

RED_COLOR = "#8B2635"
WHITE_COLOR = "#C4A052"

plt.rcParams["font.family"] = "DejaVu Serif"
plt.rcParams["axes.edgecolor"] = "#444444"
plt.rcParams["axes.linewidth"] = 0.8


# ---------------------------------------------------------------------------
# Data Loading & Deduplication
# ---------------------------------------------------------------------------
def load_deduplicated_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load red and white wine CSVs and drop exact duplicate rows."""
    red_raw = pd.read_csv(DATA_DIR / "winequality-red.csv", sep=";")
    white_raw = pd.read_csv(DATA_DIR / "winequality-white.csv", sep=";")

    for label, df in [("red", red_raw), ("white", white_raw)]:
        if df.isna().any().any() or not np.isfinite(df.to_numpy(dtype=float)).all():
            raise ValueError(f"Missing or non-finite values found in {label} wine dataset.")

    red_clean = red_raw.drop_duplicates().reset_index(drop=True)
    white_clean = white_raw.drop_duplicates().reset_index(drop=True)

    print(
        f"Red Wine   -> raw: {len(red_raw):,}, unique: {len(red_clean):,}, "
        f"duplicates removed: {len(red_raw) - len(red_clean):,}"
    )
    print(
        f"White Wine -> raw: {len(white_raw):,}, unique: {len(white_clean):,}, "
        f"duplicates removed: {len(white_raw) - len(white_clean):,}"
    )
    return red_clean, white_clean


# ---------------------------------------------------------------------------
# Statistical Summary & Table Exports
# ---------------------------------------------------------------------------
def build_descriptive_and_outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics, skewness, IQR outliers, and quality correlation."""
    feature_cols = [col for col in df.columns if col != "quality"]
    records = []

    for col in feature_cols:
        series = df[col]
        q1 = series.quantile(0.25)
        median = series.quantile(0.50)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_mask = (series < lower_bound) | (series > upper_bound)
        outlier_count = int(outlier_mask.sum())

        records.append(
            {
                "feature": col,
                "mean": round(float(series.mean()), 4),
                "std": round(float(series.std()), 4),
                "min": round(float(series.min()), 4),
                "q1": round(float(q1), 4),
                "median": round(float(median), 4),
                "q3": round(float(q3), 4),
                "max": round(float(series.max()), 4),
                "iqr": round(float(iqr), 4),
                "skewness": round(float(series.skew()), 3),
                "iqr_lower_bound": round(float(lower_bound), 4),
                "iqr_upper_bound": round(float(upper_bound), 4),
                "iqr_outlier_count": outlier_count,
                "iqr_outlier_pct": round(outlier_count / len(df) * 100, 2),
                "pearson_corr_with_quality": round(float(series.corr(df["quality"])), 4),
            }
        )

    return pd.DataFrame(records)


def build_quality_distribution_table(red_df: pd.DataFrame, white_df: pd.DataFrame) -> pd.DataFrame:
    """Compare post-deduplication quality score counts and percentages."""
    rows = []
    for score in range(3, 10):
        red_count = int((red_df["quality"] == score).sum())
        white_count = int((white_df["quality"] == score).sum())
        rows.append(
            {
                "quality_score": score,
                "red_count": red_count,
                "red_pct": round(red_count / len(red_df) * 100, 2),
                "white_count": white_count,
                "white_pct": round(white_count / len(white_df) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def build_inter_feature_correlations(red_df: pd.DataFrame, white_df: pd.DataFrame, threshold: float = 0.45) -> pd.DataFrame:
    """Extract strong inter-feature Pearson correlation pairs (|r| >= threshold)."""
    rows = []
    for wine_type, df in [("red", red_df), ("white", white_df)]:
        feature_cols = [col for col in df.columns if col != "quality"]
        corr = df[feature_cols].corr()
        for i in range(len(feature_cols)):
            for j in range(i + 1, len(feature_cols)):
                r_val = float(corr.iloc[i, j])
                if abs(r_val) >= threshold:
                    rows.append(
                        {
                            "wine": wine_type,
                            "feature_1": feature_cols[i],
                            "feature_2": feature_cols[j],
                            "pearson_r": round(r_val, 4),
                        }
                    )
    result = pd.DataFrame(rows)
    return result.sort_values(by=["wine", "pearson_r"], key=lambda s: s.abs() if s.name == "pearson_r" else s, ascending=[True, False])


def export_tables(red_df: pd.DataFrame, white_df: pd.DataFrame) -> None:
    """Save all EDA summary tables to results/tables/."""
    red_stats = build_descriptive_and_outlier_table(red_df)
    white_stats = build_descriptive_and_outlier_table(white_df)
    quality_dist = build_quality_distribution_table(red_df, white_df)
    inter_corr = build_inter_feature_correlations(red_df, white_df)

    red_stats.to_csv(TABLES_DIR / "eda_descriptive_stats_red.csv", index=False)
    white_stats.to_csv(TABLES_DIR / "eda_descriptive_stats_white.csv", index=False)
    quality_dist.to_csv(TABLES_DIR / "eda_quality_distribution.csv", index=False)
    inter_corr.to_csv(TABLES_DIR / "eda_inter_feature_correlations.csv", index=False)

    corr_summary = pd.DataFrame(
        {
            "feature": red_stats["feature"],
            "red_corr_with_quality": red_stats["pearson_corr_with_quality"],
            "white_corr_with_quality": white_stats["pearson_corr_with_quality"],
            "red_iqr_outlier_pct": red_stats["iqr_outlier_pct"],
            "white_iqr_outlier_pct": white_stats["iqr_outlier_pct"],
        }
    )
    corr_summary.to_csv(TABLES_DIR / "eda_correlation_and_outliers_comparison.csv", index=False)
    print(f"Saved 5 CSV summary tables to {TABLES_DIR}")


# ---------------------------------------------------------------------------
# Matplotlib Visualizations
# ---------------------------------------------------------------------------
def plot_quality_distributions(red_df: pd.DataFrame, white_df: pd.DataFrame) -> None:
    """Figure 6.1: Side-by-side deduplicated quality score bar charts."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    scores = list(range(3, 10))

    for ax, df, title, color in [
        (axes[0], red_df, f"Red Wine (Deduplicated, n = {len(red_df):,})", RED_COLOR),
        (axes[1], white_df, f"White Wine (Deduplicated, n = {len(white_df):,})", WHITE_COLOR),
    ]:
        counts = [int((df["quality"] == s).sum()) for s in scores]
        pcts = [c / len(df) * 100 for c in counts]
        bars = ax.bar(scores, counts, color=color, width=0.68, edgecolor="#333333", linewidth=0.5, zorder=3)

        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Quality Score", fontsize=10)
        ax.set_ylabel("Number of Unique Samples", fontsize=10)
        ax.set_xticks(scores)
        ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        max_count = max(counts)
        ax.set_ylim(0, max_count * 1.18)
        for bar, count, pct in zip(bars, counts, pcts):
            label = f"{count}\n({pct:.1f}%)" if count > 0 else "0"
            color_txt = "#222222" if count > 0 else "#777777"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                count + max_count * 0.02,
                label,
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=color_txt,
            )

    plt.tight_layout(pad=1.5)
    plt.savefig(FIGURES_DIR / "eda_quality_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_feature_histograms(df: pd.DataFrame, wine_label: str, color: str, filename: str) -> None:
    """Figures 6.2 & 6.3: Multi-panel histograms of all 11 physicochemical features."""
    feature_cols = [col for col in df.columns if col != "quality"]
    fig, axes = plt.subplots(3, 4, figsize=(11.5, 7.6), dpi=300)
    axes_flat = axes.ravel()

    for idx, col in enumerate(feature_cols):
        ax = axes_flat[idx]
        values = df[col]
        ax.hist(values, bins=25, color=color, alpha=0.80, edgecolor="#333333", linewidth=0.45, zorder=3)
        ax.axvline(values.mean(), color="#111111", linestyle="--", linewidth=1.0, label="Mean")
        ax.axvline(values.median(), color="#1F4E79", linestyle=":", linewidth=1.2, label="Median")

        ax.set_title(f"{col.title().replace('Ph', 'pH')} (skew={values.skew():.2f})", fontsize=8.8, fontweight="bold")
        ax.set_ylabel("Count", fontsize=7.8)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.tick_params(labelsize=7.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes_flat[-1].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    axes_flat[-1].legend(handles, labels, loc="center", frameon=True, fontsize=9.5, title="Reference Lines", title_fontsize=10)

    fig.suptitle(f"{wine_label} Wine — Feature Distribution Histograms (n = {len(df):,})", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout(pad=1.2)
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def plot_standardized_boxplots(red_df: pd.DataFrame, white_df: pd.DataFrame) -> None:
    """Figure 6.4: Standardized (Z-score) horizontal boxplots highlighting skewness and outliers."""
    feature_cols = [col for col in red_df.columns if col != "quality"]
    short_labels = [
        "Fixed Acidity", "Volatile Acidity", "Citric Acid", "Residual Sugar",
        "Chlorides", "Free SO2", "Total SO2", "Density", "pH", "Sulphates", "Alcohol",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.2), dpi=300, sharey=True)
    for ax, df, title, color in [
        (axes[0], red_df, f"Red Wine (n = {len(red_df):,})", RED_COLOR),
        (axes[1], white_df, f"White Wine (n = {len(white_df):,})", WHITE_COLOR),
    ]:
        z_data = [(df[col] - df[col].mean()) / df[col].std() for col in feature_cols]
        ax.boxplot(
            z_data[::-1],
            vert=False,
            patch_artist=True,
            widths=0.58,
            flierprops=dict(marker="o", markersize=2.5, markerfacecolor=color, markeredgecolor="none", alpha=0.45),
            medianprops=dict(color="#111111", linewidth=1.3),
            whiskerprops=dict(color="#444444", linewidth=0.9),
            capprops=dict(color="#444444", linewidth=0.9),
            boxprops=dict(facecolor=color, alpha=0.68, edgecolor="#333333", linewidth=0.8),
        )
        ax.axvline(0, color="#666666", linestyle=":", linewidth=0.9)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Standardized Value (Z-Score)", fontsize=9.5)
        ax.set_xlim(-4.5, 11.5)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(range(1, len(feature_cols) + 1))
    axes[0].set_yticklabels(short_labels[::-1], fontsize=9)
    plt.tight_layout(pad=1.3)
    plt.savefig(FIGURES_DIR / "eda_feature_boxplots_outliers.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_correlation_heatmaps(red_df: pd.DataFrame, white_df: pd.DataFrame) -> None:
    """Figure 6.5: Side-by-side Pearson correlation heatmaps."""
    all_cols = list(red_df.columns)
    hm_labels = [
        "Fixed Acid.", "Vol. Acid.", "Citric Acid", "Res. Sugar",
        "Chlorides", "Free SO2", "Total SO2", "Density", "pH", "Sulphates", "Alcohol", "Quality",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), dpi=300)
    for ax, df, title in [
        (axes[0], red_df, f"Red Wine Correlation Matrix (n = {len(red_df):,})"),
        (axes[1], white_df, f"White Wine Correlation Matrix (n = {len(white_df):,})"),
    ]:
        corr_matrix = df[all_cols].corr().values
        im = ax.imshow(corr_matrix, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xticks(range(len(all_cols)))
        ax.set_yticks(range(len(all_cols)))
        ax.set_xticklabels(hm_labels, rotation=45, ha="right", fontsize=7.8)
        ax.set_yticklabels(hm_labels, fontsize=7.8)

        for i in range(len(all_cols)):
            for j in range(len(all_cols)):
                val = corr_matrix[i, j]
                text_color = "white" if abs(val) > 0.55 else "#1A1A1A"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.2, color=text_color)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.02)
    cbar.set_label("Pearson Correlation Coefficient (r)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    plt.savefig(FIGURES_DIR / "eda_correlation_heatmaps.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_key_features_vs_quality(red_df: pd.DataFrame, white_df: pd.DataFrame) -> None:
    """Figure 6.6: Class-conditional boxplots of top correlated features vs. quality."""
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.4), dpi=300)

    red_specs = [
        ("alcohol", "Alcohol (% vol.)"),
        ("volatile acidity", "Volatile Acidity (g/L)"),
        ("sulphates", "Sulphates (g/L)"),
    ]
    white_specs = [
        ("alcohol", "Alcohol (% vol.)"),
        ("density", "Density (g/cm³)"),
        ("chlorides", "Chlorides (g/L)"),
    ]

    for row_idx, (df, specs, color, wine_name) in enumerate(
        [(red_df, red_specs, RED_COLOR, "Red Wine"), (white_df, white_specs, WHITE_COLOR, "White Wine")]
    ):
        scores = sorted(df["quality"].unique())
        for col_idx, (col, ylabel) in enumerate(specs):
            ax = axes[row_idx, col_idx]
            groups = [df.loc[df["quality"] == s, col].values for s in scores]
            ax.boxplot(
                groups,
                positions=range(len(scores)),
                patch_artist=True,
                widths=0.55,
                showfliers=False,
                medianprops=dict(color="#111111", linewidth=1.3),
                boxprops=dict(facecolor=color, alpha=0.75, edgecolor="#333333", linewidth=0.8),
                whiskerprops=dict(color="#444444", linewidth=0.9),
                capprops=dict(color="#444444", linewidth=0.9),
            )
            r_val = df[col].corr(df["quality"])
            ax.set_title(f"{wine_name}: {col.title()} (r = {r_val:+.2f})", fontsize=9.5, fontweight="bold")
            ax.set_xticks(range(len(scores)))
            ax.set_xticklabels(scores, fontsize=8.5)
            ax.set_xlabel("Quality Score", fontsize=8.5)
            ax.set_ylabel(ylabel, fontsize=8.5)
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.4)
    plt.savefig(FIGURES_DIR / "eda_features_vs_quality.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    red_df, white_df = load_deduplicated_datasets()
    export_tables(red_df, white_df)

    plot_quality_distributions(red_df, white_df)
    plot_feature_histograms(red_df, "Red", RED_COLOR, "eda_histograms_red.png")
    plot_feature_histograms(white_df, "White", WHITE_COLOR, "eda_histograms_white.png")
    plot_standardized_boxplots(red_df, white_df)
    plot_correlation_heatmaps(red_df, white_df)
    plot_key_features_vs_quality(red_df, white_df)

    print(f"Saved 6 Matplotlib figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()