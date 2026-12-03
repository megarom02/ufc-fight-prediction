"""Tests for feature engineering and preprocessing."""

import numpy as np
import pandas as pd

from ufc_predictor.features import assign_era, build_feature_frame, build_preprocessor


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Fighter_A_Name": ["Fighter One", "Debut A"],
            "Fighter_B_Name": ["Fighter Two", "Debut B"],
            "Date": ["2024-05-10", "2028-11-20"],
            "Weight_Class": ["Lightweight", "Middleweight"],
            "Title_Bout": [1, 0],
            "Country": ["USA", "Brazil"],
            "Continent": ["North America", "South America"],
            "Fighter_A_Wins": [10, 0],
            "Fighter_B_Wins": [6, 0],
            "Fighter_A_Losses": [2, 0],
            "Fighter_B_Losses": [4, 0],
            "Fighter_A_Draws": [0, 0],
            "Fighter_B_Draws": [0, 0],
            "Fighter_A_Total_Fights": [12, 0],
            "Fighter_B_Total_Fights": [10, 0],
            "Fighter_A_Win_Streak": [3, 0],
            "Fighter_B_Win_Streak": [1, 0],
            "Fighter_A_Lose_Streak": [0, 0],
            "Fighter_B_Lose_Streak": [1, 0],
            "Fighter_A_Experience_Years": [6.0, 0.0],
            "Fighter_B_Experience_Years": [5.0, 0.0],
            "Fighter_A_Days_Since_Last_Fight": [120, 0],
            "Fighter_B_Days_Since_Last_Fight": [240, 0],
            "Fighter_A_Sig_Str_Landed": [40.0, 0.0],
            "Fighter_B_Sig_Str_Landed": [30.0, 0.0],
            "Fighter_A_Sig_Str_Attempted": [80.0, 0.0],
            "Fighter_B_Sig_Str_Attempted": [75.0, 0.0],
            "Fighter_A_Sig_Str_Landed_Head": [25.0, 0.0],
            "Fighter_B_Sig_Str_Landed_Head": [15.0, 0.0],
            "Fighter_A_Sig_Str_Landed_Ground": [5.0, 0.0],
            "Fighter_B_Sig_Str_Landed_Ground": [6.0, 0.0],
            "Fighter_A_Totals_Str_Landed": [50.0, 0.0],
            "Fighter_B_Totals_Str_Landed": [45.0, 0.0],
            "Fighter_A_Totals_Str_Attempted": [90.0, 0.0],
            "Fighter_B_Totals_Str_Attempted": [90.0, 0.0],
            "Fighter_A_Is_Debut": [0, 1],
            "Fighter_B_Is_Debut": [0, 1],
        }
    )


def test_assign_era_handles_post_2026_dates():
    eras = assign_era(pd.Series(["1996-05-17", "2008-07-05", "2018-10-06", "2029-06-15"]))
    assert list(eras) == ["early_ufc", "zuffa_expansion", "modern_espn", "contemporary"]


def test_feature_frame_antisymmetry_and_zero_division_safety():
    raw = _sample_raw_df()
    fwd = build_feature_frame(raw, swap_fighters=False)
    rev = build_feature_frame(raw, swap_fighters=True)

    # Zero-variance Draws column excluded
    assert "Diff_Draws" not in fwd.columns

    # No NaN or Inf produced even for double-debut zero-fight row
    numeric_cols = fwd.select_dtypes(include=[np.number]).columns
    assert np.isfinite(fwd[numeric_cols].to_numpy()).all()

    # All Diff_* features must negate exactly under Fighter A <-> B swap
    diff_cols = [c for c in fwd.columns if c.startswith("Diff_")]
    assert len(diff_cols) > 0
    for col in diff_cols:
        np.testing.assert_allclose(fwd[col].to_numpy(), -rev[col].to_numpy(), atol=1e-12)

    # Fight-level context features remain invariant under swap
    for col in ["Title_Bout", "Is_USA", "Weight_Class", "Continent", "Era", "Any_Debut", "Both_Debut"]:
        assert list(fwd[col]) == list(rev[col])

    # Double-debut indicators
    assert list(fwd["Any_Debut"]) == [0.0, 1.0]
    assert list(fwd["Both_Debut"]) == [0.0, 1.0]


def test_preprocessor_handles_unseen_categories_without_error():
    raw = _sample_raw_df()
    X_train = build_feature_frame(raw)
    X_test = X_train.copy()
    X_test.loc[0, "Weight_Class"] = "Super Heavyweight"
    X_test.loc[0, "Continent"] = "Africa"

    pre = build_preprocessor(list(X_train.columns), scale_numeric=True)
    X_tr_t = pre.fit_transform(X_train)
    X_te_t = pre.transform(X_test)
    assert X_tr_t.shape[1] == X_te_t.shape[1]
    assert np.isfinite(X_te_t).all()
