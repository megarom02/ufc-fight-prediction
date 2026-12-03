"""Dataset loading and data quality checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import DATE_COL, TARGET_COL


def safe_to_datetime(series: pd.Series) -> pd.Series:
    """Parse mixed date strings (e.g., ``YYYY-MM-DD`` and ``YYYY-MM-DD 00:00:00``)."""
    dt = pd.to_datetime(series, errors="coerce")
    if dt.isna().any():
        cleaned = series.astype(str).str.replace(r"\s+00:00:00$", "", regex=True).str.strip()
        dt = dt.fillna(pd.to_datetime(cleaned, errors="coerce"))
    if dt.isna().any():
        bad = series.loc[dt.isna()].head(5).tolist()
        raise ValueError(f"Failed to parse {int(dt.isna().sum())} date values. Examples: {bad}")
    return dt


def load_dataset(path: str | Path, sort_chronologically: bool = True) -> pd.DataFrame:
    """Load a UFC CSV dataset, parse dates, and optionally enforce chronological order."""
    df = pd.read_csv(path)
    if DATE_COL in df.columns:
        df[DATE_COL] = safe_to_datetime(df[DATE_COL])
        if sort_chronologically:
            df = df.sort_values(DATE_COL, kind="mergesort").reset_index(drop=True)
    return df


@dataclass(frozen=True)
class DataAuditReport:
    """Structured summary of dataset integrity and temporal anomalies."""

    name: str
    rows: int
    cols: int
    date_min: str
    date_max: str
    missing_values: int
    exact_duplicates: int
    swapped_pair_duplicates: int
    zero_stat_rows: int
    target_positive_rate: float | None = None


def audit_dataset(df_raw: pd.DataFrame, name: str = "dataset") -> DataAuditReport:
    """Inspect a raw UFC dataframe for missingness, duplicates, and zeroed fighter records."""
    dates = safe_to_datetime(df_raw[DATE_COL])
    missing = int(df_raw.isna().sum().sum())
    exact_dups = int(df_raw.duplicated().sum())

    # Detect bouts where the same pair of fighters appears twice on the same date (e.g., swapped A/B)
    swapped_dups = 0
    if {"Fighter_A_Name", "Fighter_B_Name"}.issubset(df_raw.columns):
        pair_keys = [
            (tuple(sorted((str(a), str(b)))), str(d.date()))
            for a, b, d in zip(df_raw["Fighter_A_Name"], df_raw["Fighter_B_Name"], dates)
        ]
        counts = pd.Series(pair_keys).value_counts()
        swapped_dups = int((counts > 1).sum())

    # Detect rows where all Fighter A/B numerical career stats are simultaneously 0
    stat_cols = [
        c
        for c in df_raw.columns
        if (c.startswith("Fighter_A_") or c.startswith("Fighter_B_"))
        and not c.endswith("_Name")
        and not c.endswith("_Is_Debut")
    ]
    zero_stat_rows = int((df_raw[stat_cols].fillna(0).abs().sum(axis=1) == 0).sum()) if stat_cols else 0

    pos_rate = float(df_raw[TARGET_COL].mean()) if TARGET_COL in df_raw.columns else None

    return DataAuditReport(
        name=name,
        rows=len(df_raw),
        cols=df_raw.shape[1],
        date_min=str(dates.min().date()),
        date_max=str(dates.max().date()),
        missing_values=missing,
        exact_duplicates=exact_dups,
        swapped_pair_duplicates=swapped_dups,
        zero_stat_rows=zero_stat_rows,
        target_positive_rate=pos_rate,
    )


def repair_zeroed_veteran_rows(
    df_future: pd.DataFrame,
    df_history: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Restore all-zero career stats for known veterans in test_set.csv using their latest prior fight."""
    if not {"Fighter_A_Name", "Fighter_B_Name"}.issubset(df_future.columns):
        return df_future.copy(), 0

    metric_names = [
        c.removeprefix("Fighter_A_")
        for c in df_future.columns
        if c.startswith("Fighter_A_")
        and f"Fighter_B_{c.removeprefix('Fighter_A_')}" in df_future.columns
        and not c.endswith("_Name")
    ]
    non_debut_metrics = [m for m in metric_names if m != "Is_Debut"]
    if not non_debut_metrics:
        return df_future.copy(), 0

    # Build a strictly chronological lookup of each fighter's valid non-zero appearances
    # from history + earlier valid rows of df_future.
    latest_valid: dict[str, tuple[pd.Timestamp, dict[str, float]]] = {}

    def _ingest_frame(frame: pd.DataFrame) -> None:
        if frame.empty or DATE_COL not in frame.columns:
            return
        dates = safe_to_datetime(frame[DATE_COL])
        order = dates.argsort(kind="mergesort")
        for idx in order:
            row = frame.iloc[idx]
            dt = dates.iloc[idx]
            for side in ("A", "B"):
                pfx = f"Fighter_{side}_"
                name = str(row[f"{pfx}Name"])
                vals = {m: float(row[f"{pfx}{m}"]) for m in metric_names if f"{pfx}{m}" in frame.columns}
                stat_sum = sum(abs(vals.get(m, 0.0)) for m in non_debut_metrics)
                if stat_sum > 0.0:
                    prev = latest_valid.get(name)
                    if prev is None or dt >= prev[0]:
                        latest_valid[name] = (dt, vals)

    _ingest_frame(df_history)

    repaired = df_future.copy()
    future_dates = safe_to_datetime(repaired[DATE_COL]) if DATE_COL in repaired.columns else None
    repaired_slots = 0

    order = (
        future_dates.argsort(kind="mergesort").to_numpy()
        if future_dates is not None
        else range(len(repaired))
    )

    for idx in order:
        row_idx = repaired.index[idx]
        dt = future_dates.iloc[idx] if future_dates is not None else pd.Timestamp.max
        for side in ("A", "B"):
            pfx = f"Fighter_{side}_"
            name = str(repaired.at[row_idx, f"{pfx}Name"])
            stat_sum = sum(abs(float(repaired.at[row_idx, f"{pfx}{m}"])) for m in non_debut_metrics)
            if stat_sum == 0.0:
                prior = latest_valid.get(name)
                if prior is not None and prior[0] < dt:
                    for m, val in prior[1].items():
                        if f"{pfx}{m}" in repaired.columns:
                            repaired.at[row_idx, f"{pfx}{m}"] = val
                    if f"{pfx}Is_Debut" in repaired.columns:
                        repaired.at[row_idx, f"{pfx}Is_Debut"] = 0
                    repaired_slots += 1
            else:
                vals = {m: float(repaired.at[row_idx, f"{pfx}{m}"]) for m in metric_names}
                prev = latest_valid.get(name)
                if prev is None or dt >= prev[0]:
                    latest_valid[name] = (dt, vals)

    return repaired, repaired_slots
