"""TimeSeriesSplit cross-validation and permutation importance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit

from .config import DATE_COL, N_SPLITS, RANDOM_STATE, TARGET_COL
from .elo import add_causal_elo_features
from .features import build_feature_frame
from .models import build_model_registry, predict_antisymmetric_proba


@dataclass
class EvaluationBundle:
    """Container holding per-fold metrics, aggregated summaries, and fold metadata."""

    fold_results: pd.DataFrame
    summary: pd.DataFrame
    fold_metadata: list[dict[str, object]]
    best_model_name: str


def run_time_series_cv(
    df_train: pd.DataFrame,
    *,
    n_splits: int = N_SPLITS,
    use_symmetry: bool = True,
    include_rate_features: bool = True,
    include_elo: bool = True,
    model_names: list[str] | None = None,
) -> EvaluationBundle:
    """Evaluate all models with chronological TimeSeriesSplit CV."""
    df_sorted = df_train.sort_values(DATE_COL, kind="mergesort").reset_index(drop=True)
    if include_elo:
        df_sorted, _ = add_causal_elo_features(df_sorted)
    X_fwd = build_feature_frame(
        df_sorted, swap_fighters=False, include_rate_features=include_rate_features
    )
    X_rev = build_feature_frame(
        df_sorted, swap_fighters=True, include_rate_features=include_rate_features
    )
    y = df_sorted[TARGET_COL].astype(int).to_numpy()
    y_rev = 1 - y

    registry = build_model_registry(list(X_fwd.columns))
    if model_names is not None:
        registry = {k: v for k, v in registry.items() if k in model_names}

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_rows: list[dict[str, object]] = []
    fold_meta: list[dict[str, object]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(tscv.split(X_fwd), start=1):
        tr_dates = df_sorted.iloc[tr_idx][DATE_COL]
        va_dates = df_sorted.iloc[va_idx][DATE_COL]
        fold_meta.append(
            {
                "fold": fold_idx,
                "train_start": str(tr_dates.min().date()),
                "train_end": str(tr_dates.max().date()),
                "train_n": int(len(tr_idx)),
                "train_pos_rate": float(y[tr_idx].mean()),
                "val_start": str(va_dates.min().date()),
                "val_end": str(va_dates.max().date()),
                "val_n": int(len(va_idx)),
                "val_pos_rate": float(y[va_idx].mean()),
            }
        )

        X_va = X_fwd.iloc[va_idx]
        X_va_rev = X_rev.iloc[va_idx]
        y_va = y[va_idx]

        for name, base_model in registry.items():
            model = clone(base_model)
            if use_symmetry and not isinstance(model, DummyClassifier):
                X_tr = pd.concat([X_fwd.iloc[tr_idx], X_rev.iloc[tr_idx]], ignore_index=True)
                y_tr = np.concatenate([y[tr_idx], y_rev[tr_idx]])
            else:
                X_tr = X_fwd.iloc[tr_idx]
                y_tr = y[tr_idx]

            model.fit(X_tr, y_tr)
            proba = predict_antisymmetric_proba(
                model, X_va, X_va_rev if use_symmetry else None
            )
            preds = (proba >= 0.5).astype(int)

            fold_rows.append(
                {
                    "Fold": fold_idx,
                    "Model": name,
                    "Accuracy": float(accuracy_score(y_va, preds)),
                    "Macro_F1": float(f1_score(y_va, preds, average="macro")),
                    "Pos_F1": float(f1_score(y_va, preds, zero_division=0)),
                    "Precision": float(precision_score(y_va, preds, zero_division=0)),
                    "Recall": float(recall_score(y_va, preds, zero_division=0)),
                    "ROC_AUC": float(roc_auc_score(y_va, proba)),
                    "Log_Loss": float(log_loss(y_va, np.clip(proba, 1e-15, 1.0 - 1e-15))),
                    "Brier": float(brier_score_loss(y_va, proba)),
                }
            )

    fold_df = pd.DataFrame(fold_rows)
    metric_cols = ["ROC_AUC", "Accuracy", "Macro_F1", "Pos_F1", "Log_Loss", "Brier"]
    agg = fold_df.groupby("Model", sort=False)[metric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["Model"] + [f"{m}_{s}" for m, s in agg.columns[1:]]
    summary = agg.sort_values("ROC_AUC_mean", ascending=False).reset_index(drop=True)

    non_dummy = summary[summary["Model"] != "Dummy (Majority)"]
    best_model_name = str(non_dummy.iloc[0]["Model"]) if not non_dummy.empty else str(summary.iloc[0]["Model"])

    return EvaluationBundle(
        fold_results=fold_df,
        summary=summary,
        fold_metadata=fold_meta,
        best_model_name=best_model_name,
    )


def compute_temporal_permutation_importance(
    df_train: pd.DataFrame,
    model_name: str = "Logistic Regression",
    *,
    n_splits: int = N_SPLITS,
    use_symmetry: bool = True,
    include_elo: bool = True,
    n_repeats: int = 10,
) -> pd.DataFrame:
    """Compute out-of-sample permutation importance (ROC-AUC) on the final temporal fold."""
    df_sorted = df_train.sort_values(DATE_COL, kind="mergesort").reset_index(drop=True)
    if include_elo:
        df_sorted, _ = add_causal_elo_features(df_sorted)
    X_fwd = build_feature_frame(df_sorted, swap_fighters=False, include_rate_features=True)
    X_rev = build_feature_frame(df_sorted, swap_fighters=True, include_rate_features=True)
    y = df_sorted[TARGET_COL].astype(int).to_numpy()
    y_rev = 1 - y

    splits = list(TimeSeriesSplit(n_splits=n_splits).split(X_fwd))
    tr_idx, va_idx = splits[-1]

    model = build_model_registry(list(X_fwd.columns))[model_name]
    if use_symmetry:
        X_tr = pd.concat([X_fwd.iloc[tr_idx], X_rev.iloc[tr_idx]], ignore_index=True)
        y_tr = np.concatenate([y[tr_idx], y_rev[tr_idx]])
    else:
        X_tr = X_fwd.iloc[tr_idx]
        y_tr = y[tr_idx]

    model.fit(X_tr, y_tr)
    perm = permutation_importance(
        model,
        X_fwd.iloc[va_idx],
        y[va_idx],
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "Feature": X_fwd.columns,
                "Importance_Mean": perm.importances_mean,
                "Importance_Std": perm.importances_std,
            }
        )
        .sort_values("Importance_Mean", ascending=False)
        .reset_index(drop=True)
    )
