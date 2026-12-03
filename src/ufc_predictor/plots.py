"""Evaluation and feature importance plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DATE_COL, TARGET_COL

BG_COLOR = "#FFFFFF"
TEXT_COLOR = "#1F2328"
GRID_COLOR = "#E5E7EB"
PRIMARY = "#D92D20"
SECONDARY = "#2563EB"
TERTIARY = "#0D9488"
MUTED = "#64748B"
AMBER = "#D97706"


def _apply_clean_style(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_COLOR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=TEXT_COLOR, labelsize=9.5)
    ax.grid(axis="both", linestyle="--", linewidth=0.6, color=GRID_COLOR, alpha=0.9)
    ax.set_axisbelow(True)


def plot_era_and_target_shift(df_train: pd.DataFrame, out_path: Path) -> None:
    """Plot annual UFC fight volume and Fighter-A win rate (1994-2023)."""
    df = df_train.copy()
    df["Year"] = pd.to_datetime(df[DATE_COL]).dt.year
    yearly = (
        df.groupby("Year")
        .agg(fights=(TARGET_COL, "size"), win_rate=(TARGET_COL, "mean"))
        .reset_index()
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.1, 1.0]}
    )
    fig.patch.set_facecolor(BG_COLOR)

    # Top panel: Fight volume per year
    ax1.bar(yearly["Year"], yearly["fights"], color=SECONDARY, alpha=0.85, width=0.75)
    _apply_clean_style(ax1)
    y_max = float(yearly["fights"].max())
    ax1.set_ylim(0, y_max * 1.16)
    ax1.set_ylabel("Fights per Year", color=TEXT_COLOR, fontweight="bold")
    ax1.set_title(
        "UFC Dataset Evolution (1994-2023): Volume Growth & Fighter-A Label Shift",
        color=TEXT_COLOR,
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    for year_cut, label in [(2000.5, "Zuffa Era"), (2013.5, "Modern Era"), (2020.5, "Contemporary")]:
        ax1.axvline(year_cut, color=MUTED, linestyle=":", linewidth=1.1)
        ax1.text(year_cut + 0.3, y_max * 1.05, label, fontsize=8.8, fontweight="bold", color=MUTED)

    # Bottom panel: Fighter_A win-rate drift
    ax2.plot(
        yearly["Year"],
        yearly["win_rate"] * 100.0,
        color=PRIMARY,
        linewidth=2.2,
        marker="o",
        markersize=4.5,
        label="Annual Fighter A Win Rate (%)",
    )
    ax2.axhline(50.0, color=MUTED, linestyle="--", linewidth=1.2, label="50% Symmetric Parity")
    ax2.fill_between(
        yearly["Year"],
        50.0,
        yearly["win_rate"] * 100.0,
        where=yearly["win_rate"] * 100.0 >= 50.0,
        color=PRIMARY,
        alpha=0.12,
        interpolate=True,
    )
    _apply_clean_style(ax2)
    ax2.set_ylabel("Fighter A Win Rate (%)", color=TEXT_COLOR, fontweight="bold")
    ax2.set_xlabel("Year", color=TEXT_COLOR, fontweight="bold")
    ax2.set_ylim(38, 102)
    ax2.legend(loc="upper right", frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=9)
    for year_cut in (2000.5, 2013.5, 2020.5):
        ax2.axvline(year_cut, color=MUTED, linestyle=":", linewidth=1.1)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)


def plot_model_comparison(
    summary_sym: pd.DataFrame,
    summary_nosym: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot side-by-side ROC-AUC and Accuracy comparing models with & without symmetry."""
    models_order = [m for m in summary_sym["Model"].tolist() if m != "Dummy (Majority)"]
    sym_idx = summary_sym.set_index("Model").loc[models_order]
    nosym_idx = summary_nosym.set_index("Model").loc[models_order]

    y_pos = np.arange(len(models_order))
    height = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    fig.patch.set_facecolor(BG_COLOR)

    # Panel 1: ROC-AUC
    ax1.barh(
        y_pos + height / 2,
        nosym_idx["ROC_AUC_mean"],
        height=height,
        xerr=nosym_idx["ROC_AUC_std"],
        color="#94A3B8",
        alpha=0.85,
        capsize=3,
        label="Without Symmetry",
    )
    ax1.barh(
        y_pos - height / 2,
        sym_idx["ROC_AUC_mean"],
        height=height,
        xerr=sym_idx["ROC_AUC_std"],
        color=PRIMARY,
        alpha=0.92,
        capsize=3,
        label="With Symmetry Augmentation",
    )
    ax1.axvline(0.50, color=MUTED, linestyle="--", linewidth=1.0)
    _apply_clean_style(ax1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models_order, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0.48, 0.648)
    ax1.set_xlabel("ROC-AUC (5-Fold TimeSeriesSplit)", color=TEXT_COLOR, fontweight="bold")
    ax1.set_title("Ranking Quality (ROC-AUC)", color=TEXT_COLOR, fontweight="bold")
    for i, val in enumerate(sym_idx["ROC_AUC_mean"]):
        ax1.text(val + sym_idx["ROC_AUC_std"].iloc[i] + 0.002, i - height / 2, f"{val:.4f}", va="center", fontsize=8.5, fontweight="bold", color=TEXT_COLOR)

    # Panel 2: Accuracy
    ax2.barh(
        y_pos + height / 2,
        nosym_idx["Accuracy_mean"] * 100.0,
        height=height,
        xerr=nosym_idx["Accuracy_std"] * 100.0,
        color="#94A3B8",
        alpha=0.85,
        capsize=3,
        label="Without Symmetry",
    )
    ax2.barh(
        y_pos - height / 2,
        sym_idx["Accuracy_mean"] * 100.0,
        height=height,
        xerr=sym_idx["Accuracy_std"] * 100.0,
        color=SECONDARY,
        alpha=0.92,
        capsize=3,
        label="With Symmetry Augmentation",
    )
    ax2.axvline(50.0, color=MUTED, linestyle="--", linewidth=1.0)
    _apply_clean_style(ax2)
    ax2.set_xlim(48.0, 62.5)
    ax2.set_xlabel("Accuracy % (5-Fold TimeSeriesSplit)", color=TEXT_COLOR, fontweight="bold")
    ax2.set_title("Classification Accuracy (%)", color=TEXT_COLOR, fontweight="bold")
    for i, val in enumerate(sym_idx["Accuracy_mean"] * 100.0):
        ax2.text(val + sym_idx["Accuracy_std"].iloc[i] * 100.0 + 0.25, i - height / 2, f"{val:.2f}%", va="center", fontsize=8.5, fontweight="bold", color=TEXT_COLOR)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(
        "5-Fold Chronological Cross-Validation: Impact of Fighter-Swap Symmetry Augmentation",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT_COLOR,
        y=1.08,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)


def plot_fold_stability(
    fold_results: pd.DataFrame,
    fold_metadata: list[dict[str, object]],
    out_path: Path,
) -> None:
    """Plot per-fold ROC-AUC across chronological windows (2009-2023)."""
    focus_models = [
        ("Logistic Regression", PRIMARY, "o"),
        ("Soft-Voting Ensemble", SECONDARY, "s"),
        ("Random Forest", TERTIARY, "^"),
        ("SVM (RBF)", AMBER, "D"),
        ("HistGradientBoosting", "#7C3AED", "v"),
    ]
    x_labels = [
        f"Fold {m['fold']}\n({str(m['val_start'])[:4]}-{str(m['val_end'])[:4]})"
        for m in fold_metadata
    ]
    x = np.arange(len(x_labels))

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    fig.patch.set_facecolor(BG_COLOR)

    for model_name, color, marker in focus_models:
        sub = fold_results[fold_results["Model"] == model_name].sort_values("Fold")
        if sub.empty:
            continue
        ax.plot(
            x,
            sub["ROC_AUC"],
            label=f"{model_name} (mean={sub['ROC_AUC'].mean():.4f})",
            color=color,
            marker=marker,
            linewidth=2.1,
            markersize=6.5,
        )

    ax.axhline(0.50, color=MUTED, linestyle="--", linewidth=1.1, label="Random Chance (0.50)")
    _apply_clean_style(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Out-of-Sample ROC-AUC", color=TEXT_COLOR, fontweight="bold")
    ax.set_title(
        "Temporal Generalization Across 5 Chronological Test Windows (1,239 Fights per Fold)",
        color=TEXT_COLOR,
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylim(0.49, 0.655)
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=8.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)


def plot_permutation_importance(imp_df: pd.DataFrame, out_path: Path, top_n: int = 15) -> None:
    """Plot top-N out-of-sample permutation importances (ROC-AUC drop) on the latest fold."""
    top = imp_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    fig.patch.set_facecolor(BG_COLOR)

    colors = [PRIMARY if v > 0 else MUTED for v in top["Importance_Mean"]]
    ax.barh(
        top["Feature"],
        top["Importance_Mean"],
        xerr=top["Importance_Std"],
        color=colors,
        alpha=0.9,
        capsize=3,
        height=0.68,
    )
    ax.axvline(0.0, color=TEXT_COLOR, linewidth=0.9)
    _apply_clean_style(ax)
    ax.set_xlabel("Mean ROC-AUC Drop Upon Permutation (Fold 5: 2021-2023)", color=TEXT_COLOR, fontweight="bold")
    ax.set_title(
        f"Top {top_n} Predictive Signals (Out-of-Sample Permutation Importance)",
        color=TEXT_COLOR,
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
