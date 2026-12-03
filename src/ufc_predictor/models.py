"""Model pipelines and fighter-swap probability averaging."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .config import RANDOM_STATE
from .features import build_preprocessor


def _make_logistic_pipeline(feature_columns: list[str], c_value: float = 0.005) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(feature_columns, scale_numeric=True)),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _make_svm_pipeline(feature_columns: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(feature_columns, scale_numeric=True)),
            (
                "clf",
                CalibratedClassifierCV(
                    estimator=SVC(
                        kernel="rbf",
                        C=0.5,
                        gamma="scale",
                        random_state=RANDOM_STATE,
                    ),
                    cv=3,
                    ensemble=False,
                ),
            ),
        ]
    )


def _make_rf_pipeline(feature_columns: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(feature_columns, scale_numeric=False)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=500,
                    max_depth=10,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _make_extra_trees_pipeline(feature_columns: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(feature_columns, scale_numeric=False)),
            (
                "clf",
                ExtraTreesClassifier(
                    n_estimators=500,
                    max_depth=12,
                    min_samples_leaf=5,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _make_hgb_pipeline(feature_columns: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor(feature_columns, scale_numeric=False)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.025,
                    max_depth=3,
                    max_leaf_nodes=12,
                    min_samples_leaf=50,
                    l2_regularization=10.0,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_model_registry(feature_columns: list[str]) -> dict[str, BaseEstimator]:
    """Build the full benchmark suite of baseline, classical, tree, and ensemble models."""
    diff_only = [c for c in feature_columns if c.startswith("Diff_")] or feature_columns

    ensemble = VotingClassifier(
        estimators=[
            ("lr", _make_logistic_pipeline(diff_only, c_value=0.005)),
            ("rf", _make_rf_pipeline(feature_columns)),
            ("hgb", _make_hgb_pipeline(feature_columns)),
            ("et", _make_extra_trees_pipeline(feature_columns)),
        ],
        voting="soft",
        weights=[2.0, 1.5, 1.0, 1.0],
    )

    return {
        "Dummy (Majority)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": _make_logistic_pipeline(feature_columns, c_value=0.005),
        "SVM (RBF)": _make_svm_pipeline(feature_columns),
        "Random Forest": _make_rf_pipeline(feature_columns),
        "Extra Trees": _make_extra_trees_pipeline(feature_columns),
        "HistGradientBoosting": _make_hgb_pipeline(feature_columns),
        "Soft-Voting Ensemble": ensemble,
    }


def predict_antisymmetric_proba(
    model: BaseEstimator,
    X_fwd: pd.DataFrame,
    X_rev: pd.DataFrame | None = None,
) -> np.ndarray:
    """Predict P(Fighter_A wins), averaging with the swapped matchup if X_rev is given."""
    p_fwd = model.predict_proba(X_fwd)[:, 1]
    if X_rev is None or isinstance(model, DummyClassifier):
        return p_fwd
    p_rev = model.predict_proba(X_rev)[:, 1]
    return 0.5 * (p_fwd + (1.0 - p_rev))
