"""Tests for time-series CV, swap averaging, and the CLI."""

import numpy as np
import pandas as pd

from ufc_predictor.cli import main as cli_main
from ufc_predictor.evaluation import run_time_series_cv
from ufc_predictor.features import build_feature_frame
from ufc_predictor.models import build_model_registry, predict_antisymmetric_proba


def _make_synthetic_dataset(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2015-01-01", periods=n, freq="15D")
    a_wins = rng.integers(0, 15, size=n)
    b_wins = rng.integers(0, 15, size=n)
    a_losses = rng.integers(0, 8, size=n)
    b_losses = rng.integers(0, 8, size=n)
    a_tf = np.maximum(a_wins + a_losses, 1)
    b_tf = np.maximum(b_wins + b_losses, 1)
    signal = (a_wins / a_tf) - (b_wins / b_tf) + rng.normal(0, 0.25, size=n)
    winner = (signal > 0).astype(int)

    return pd.DataFrame(
        {
            "Fighter_A_Name": [f"A_{i}" for i in range(n)],
            "Fighter_B_Name": [f"B_{i}" for i in range(n)],
            "Date": dates.strftime("%Y-%m-%d"),
            "Weight_Class": rng.choice(["Lightweight", "Welterweight", "Middleweight"], size=n),
            "Title_Bout": rng.integers(0, 2, size=n),
            "Country": rng.choice(["USA", "Brazil", "UK"], size=n),
            "Continent": rng.choice(["North America", "South America", "Europe"], size=n),
            "Fighter_A_Wins": a_wins,
            "Fighter_B_Wins": b_wins,
            "Fighter_A_Losses": a_losses,
            "Fighter_B_Losses": b_losses,
            "Fighter_A_Draws": np.zeros(n),
            "Fighter_B_Draws": np.zeros(n),
            "Fighter_A_Total_Fights": a_tf,
            "Fighter_B_Total_Fights": b_tf,
            "Fighter_A_Win_Streak": rng.integers(0, 5, size=n),
            "Fighter_B_Win_Streak": rng.integers(0, 5, size=n),
            "Fighter_A_Lose_Streak": rng.integers(0, 3, size=n),
            "Fighter_B_Lose_Streak": rng.integers(0, 3, size=n),
            "Fighter_A_Experience_Years": rng.uniform(0.5, 10.0, size=n),
            "Fighter_B_Experience_Years": rng.uniform(0.5, 10.0, size=n),
            "Fighter_A_Days_Since_Last_Fight": rng.integers(30, 400, size=n),
            "Fighter_B_Days_Since_Last_Fight": rng.integers(30, 400, size=n),
            "Fighter_A_Sig_Str_Landed": rng.uniform(5, 60, size=n),
            "Fighter_B_Sig_Str_Landed": rng.uniform(5, 60, size=n),
            "Fighter_A_Sig_Str_Attempted": rng.uniform(60, 120, size=n),
            "Fighter_B_Sig_Str_Attempted": rng.uniform(60, 120, size=n),
            "Fighter_A_Sig_Str_Landed_Head": rng.uniform(2, 30, size=n),
            "Fighter_B_Sig_Str_Landed_Head": rng.uniform(2, 30, size=n),
            "Fighter_A_Sig_Str_Landed_Ground": rng.uniform(0, 15, size=n),
            "Fighter_B_Sig_Str_Landed_Ground": rng.uniform(0, 15, size=n),
            "Fighter_A_Totals_Str_Landed": rng.uniform(10, 80, size=n),
            "Fighter_B_Totals_Str_Landed": rng.uniform(10, 80, size=n),
            "Fighter_A_Totals_Str_Attempted": rng.uniform(80, 160, size=n),
            "Fighter_B_Totals_Str_Attempted": rng.uniform(80, 160, size=n),
            "Fighter_A_Is_Debut": np.zeros(n),
            "Fighter_B_Is_Debut": np.zeros(n),
            "Fight_ID": [f"fight_{i}" for i in range(n)],
            "Winner_A": winner,
        }
    )


def test_time_series_cv_preserves_strict_chronological_order():
    df = _make_synthetic_dataset(120)
    # Deliberately shuffle input rows to ensure CV sorts chronologically
    df_shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    df_shuffled["Date"] = pd.to_datetime(df_shuffled["Date"])

    bundle = run_time_series_cv(
        df_shuffled,
        n_splits=3,
        use_symmetry=True,
        model_names=["Dummy (Majority)", "Logistic Regression", "Random Forest"],
    )
    assert len(bundle.fold_metadata) == 3
    for meta in bundle.fold_metadata:
        assert meta["train_end"] <= meta["val_start"]

    assert set(bundle.summary["Model"]) == {
        "Dummy (Majority)",
        "Logistic Regression",
        "Random Forest",
    }
    assert bundle.best_model_name in {"Logistic Regression", "Random Forest"}


def test_antisymmetric_inference_sums_to_one():
    df = _make_synthetic_dataset(80)
    X_fwd = build_feature_frame(df, swap_fighters=False)
    X_rev = build_feature_frame(df, swap_fighters=True)
    y = df["Winner_A"].to_numpy()

    model = build_model_registry(list(X_fwd.columns))["Logistic Regression"]
    model.fit(pd.concat([X_fwd, X_rev], ignore_index=True), np.concatenate([y, 1 - y]))

    p_ab = predict_antisymmetric_proba(model, X_fwd, X_rev)
    p_ba = predict_antisymmetric_proba(model, X_rev, X_fwd)
    np.testing.assert_allclose(p_ab + p_ba, np.ones_like(p_ab), atol=1e-12)


def test_cli_audit_only(tmp_path):
    df = _make_synthetic_dataset(30)
    df.to_csv(tmp_path / "train_set.csv", index=False)
    df.drop(columns=["Winner_A"]).to_csv(tmp_path / "test_set.csv", index=False)
    pd.DataFrame({"Fight_ID": df["Fight_ID"], "Winner": 1}).to_csv(
        tmp_path / "sample_submission.csv", index=False
    )

    rc = cli_main(["--data-dir", str(tmp_path), "--audit-only"])
    assert rc == 0
