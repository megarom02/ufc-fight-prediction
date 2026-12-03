"""Feature engineering and preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    BAYES_WIN_RATE_PRIOR,
    CATEGORICAL_FEATURES,
    DATE_COL,
    ERA_LABELS,
    ERA_YEAR_BINS,
    IGNORED_FIGHTER_METRICS,
)
from .data import safe_to_datetime


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> np.ndarray:
    """Compute element-wise numerator / denominator, returning 0.0 where denominator <= 0."""
    num = numerator.to_numpy(dtype=float)
    den = denominator.to_numpy(dtype=float)
    return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0)


def assign_era(dates: pd.Series) -> pd.Series:
    """Map fight dates into open-ended historical UFC eras."""
    dt = safe_to_datetime(dates)
    return pd.cut(
        dt.dt.year,
        bins=ERA_YEAR_BINS,
        labels=ERA_LABELS,
    ).astype(str)


def build_feature_frame(
    df_raw: pd.DataFrame,
    *,
    swap_fighters: bool = False,
    include_rate_features: bool = True,
) -> pd.DataFrame:
    """Build fighter-difference and rate features from raw bout rows.

    Set swap_fighters=True to mirror Fighter A and Fighter B for training augmentation.
    """
    a_pfx, b_pfx = ("Fighter_B_", "Fighter_A_") if swap_fighters else ("Fighter_A_", "Fighter_B_")

    out = pd.DataFrame(index=df_raw.index)

    # Fight-level contextual features (invariant to Fighter A/B swap)
    out["Title_Bout"] = (
        df_raw["Title_Bout"].astype(float) if "Title_Bout" in df_raw.columns else 0.0
    )
    out["Is_USA"] = (
        (df_raw["Country"].astype(str) == "USA").astype(float)
        if "Country" in df_raw.columns
        else 0.0
    )
    out["Weight_Class"] = (
        df_raw["Weight_Class"].astype(str) if "Weight_Class" in df_raw.columns else "Unknown"
    )
    out["Continent"] = (
        df_raw["Continent"].astype(str) if "Continent" in df_raw.columns else "Unknown"
    )
    out["Era"] = assign_era(df_raw[DATE_COL]) if DATE_COL in df_raw.columns else "contemporary"

    # Discover paired Fighter_A / Fighter_B metrics dynamically
    metrics = [
        c.removeprefix("Fighter_A_")
        for c in df_raw.columns
        if c.startswith("Fighter_A_") and c.removeprefix("Fighter_A_") not in IGNORED_FIGHTER_METRICS
    ]

    for metric in metrics:
        col_a = f"{a_pfx}{metric}"
        col_b = f"{b_pfx}{metric}"
        if col_a in df_raw.columns and col_b in df_raw.columns:
            out[f"Diff_{metric}"] = df_raw[col_a].astype(float) - df_raw[col_b].astype(float)

    if include_rate_features:
        per_side: dict[str, dict[str, np.ndarray]] = {}
        for side, pfx in (("A", a_pfx), ("B", b_pfx)):
            stats: dict[str, np.ndarray] = {}
            if {f"{pfx}Wins", f"{pfx}Total_Fights"}.issubset(df_raw.columns):
                stats["Win_Rate"] = _safe_ratio(df_raw[f"{pfx}Wins"], df_raw[f"{pfx}Total_Fights"])
                prior = float(BAYES_WIN_RATE_PRIOR)
                stats["Bayes_Win_Rate"] = (
                    df_raw[f"{pfx}Wins"].to_numpy(dtype=float) + 0.5 * prior
                ) / (
                    np.clip(df_raw[f"{pfx}Total_Fights"].to_numpy(dtype=float), 0.0, None) + prior
                )
            if {f"{pfx}Losses", f"{pfx}Total_Fights"}.issubset(df_raw.columns):
                stats["Loss_Rate"] = _safe_ratio(df_raw[f"{pfx}Losses"], df_raw[f"{pfx}Total_Fights"])
            if {f"{pfx}Sig_Str_Landed", f"{pfx}Sig_Str_Attempted"}.issubset(df_raw.columns):
                stats["Sig_Str_Acc"] = _safe_ratio(
                    df_raw[f"{pfx}Sig_Str_Landed"], df_raw[f"{pfx}Sig_Str_Attempted"]
                )
            if {f"{pfx}Totals_Str_Landed", f"{pfx}Totals_Str_Attempted"}.issubset(df_raw.columns):
                stats["Total_Str_Acc"] = _safe_ratio(
                    df_raw[f"{pfx}Totals_Str_Landed"], df_raw[f"{pfx}Totals_Str_Attempted"]
                )
            if {f"{pfx}Sig_Str_Landed_Head", f"{pfx}Sig_Str_Landed"}.issubset(df_raw.columns):
                stats["Head_Str_Share"] = _safe_ratio(
                    df_raw[f"{pfx}Sig_Str_Landed_Head"], df_raw[f"{pfx}Sig_Str_Landed"]
                )
            if {f"{pfx}Sig_Str_Landed_Ground", f"{pfx}Sig_Str_Landed"}.issubset(df_raw.columns):
                stats["Ground_Str_Share"] = _safe_ratio(
                    df_raw[f"{pfx}Sig_Str_Landed_Ground"], df_raw[f"{pfx}Sig_Str_Landed"]
                )
            if {f"{pfx}Win_Streak", f"{pfx}Lose_Streak"}.issubset(df_raw.columns):
                stats["Net_Streak"] = (
                    df_raw[f"{pfx}Win_Streak"].to_numpy(dtype=float)
                    - df_raw[f"{pfx}Lose_Streak"].to_numpy(dtype=float)
                )
            if {f"{pfx}Total_Fights", f"{pfx}Experience_Years"}.issubset(df_raw.columns):
                exp_floor = np.maximum(df_raw[f"{pfx}Experience_Years"].to_numpy(dtype=float), 0.5)
                stats["Activity_Rate"] = df_raw[f"{pfx}Total_Fights"].to_numpy(dtype=float) / exp_floor
                stats["Log_Total_Fights"] = np.log1p(
                    np.clip(df_raw[f"{pfx}Total_Fights"].to_numpy(dtype=float), 0.0, None)
                )
            if f"{pfx}Days_Since_Last_Fight" in df_raw.columns:
                stats["Log_Layoff_Days"] = np.log1p(
                    np.clip(df_raw[f"{pfx}Days_Since_Last_Fight"].to_numpy(dtype=float), 0.0, None)
                )
            per_side[side] = stats

        for feat_name in per_side["A"]:
            if feat_name in per_side["B"]:
                out[f"Diff_{feat_name}"] = per_side["A"][feat_name] - per_side["B"][feat_name]

        # Symmetric debut indicators (preserved even when Diff_Is_Debut == 0)
        if {f"{a_pfx}Is_Debut", f"{b_pfx}Is_Debut"}.issubset(df_raw.columns):
            da = df_raw[f"{a_pfx}Is_Debut"].astype(float) == 1.0
            db = df_raw[f"{b_pfx}Is_Debut"].astype(float) == 1.0
            out["Any_Debut"] = (da | db).astype(float)
            out["Both_Debut"] = (da & db).astype(float)

    return out


def build_preprocessor(
    feature_columns: list[str],
    *,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build the numeric/categorical preprocessing ColumnTransformer."""
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in feature_columns]
    num_cols = [c for c in feature_columns if c not in cat_cols]

    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
