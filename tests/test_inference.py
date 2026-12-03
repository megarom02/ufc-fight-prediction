"""Tests for matchup prediction and web model export."""

import json

import numpy as np
import pandas as pd
import pytest

from ufc_predictor.cli import main as cli_main
from ufc_predictor.inference import (
    MatchupPredictor,
    export_web_bundle,
    score_exported_model,
    serialize_linear_model,
)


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


def test_matchup_predictor_antisymmetry_and_json_parity(tmp_path):
    df = _make_synthetic_dataset(140)
    predictor = MatchupPredictor.fit_from_dataframes(df, model_name="Logistic Regression")

    f1 = "A_10"
    f2 = "B_25"
    pred_ab = predictor.predict_matchup(f1, f2, weight_class="Lightweight", title_bout=True)
    pred_ba = predictor.predict_matchup(f2, f1, weight_class="Lightweight", title_bout=True)

    # Symmetry check: P(A beats B) + P(B beats A) == 1.0
    assert pred_ab.prob_a + pred_ba.prob_a == pytest.approx(1.0, abs=1e-12)
    assert pred_ab.prob_a + pred_ab.prob_b == pytest.approx(1.0, abs=1e-12)
    assert pred_ab.predicted_winner == pred_ba.predicted_winner
    assert len(pred_ab.top_factors) > 0

    # Check that exported JSON weights match scikit-learn predictions
    payload = serialize_linear_model(predictor)
    p_json_ab = score_exported_model(
        payload,
        predictor.profiles[f1].stats,
        predictor.profiles[f2].stats,
        weight_class="Lightweight",
        title_bout=True,
    )
    p_json_ba = score_exported_model(
        payload,
        predictor.profiles[f2].stats,
        predictor.profiles[f1].stats,
        weight_class="Lightweight",
        title_bout=True,
    )
    assert p_json_ab == pytest.approx(pred_ab.prob_a, abs=1e-12)
    assert p_json_ba == pytest.approx(pred_ba.prob_a, abs=1e-12)
    assert p_json_ab + p_json_ba == pytest.approx(1.0, abs=1e-12)

    # Export bundle writes valid JSON files
    m_path, f_path = export_web_bundle(predictor, tmp_path / "web")
    model_data = json.loads(m_path.read_text(encoding="utf-8"))
    fighters_data = json.loads(f_path.read_text(encoding="utf-8"))
    assert model_data["model_type"] == "logistic_regression_antisymmetric"
    assert fighters_data["count"] == len(predictor.profiles)
    assert len(fighters_data["stat_keys"]) > 0


def test_matchup_predictor_skips_corrupted_zero_test_rows():
    df_train = _make_synthetic_dataset(80)
    df_test = df_train.iloc[:5].drop(columns=["Winner_A"]).copy()
    # Corrupt fighter A_0's test row with all zeros as seen in late-2025 test_set.csv
    df_test.loc[0, "Date"] = "2025-10-04 00:00:00"
    for col in df_test.columns:
        if col.startswith("Fighter_A_") and col not in ("Fighter_A_Name", "Fighter_A_Is_Debut"):
            df_test.loc[0, col] = 0.0
    df_test.loc[0, "Fighter_A_Is_Debut"] = 1

    predictor = MatchupPredictor.fit_from_dataframes(df_train, df_test=df_test)
    prof = predictor.profiles["A_0"]
    assert prof.stats["Total_Fights"] > 0.0
    assert prof.stats["Is_Debut"] == 0.0


def test_cli_matchup_command(tmp_path, capsys):
    df = _make_synthetic_dataset(60)
    df.to_csv(tmp_path / "train_set.csv", index=False)
    df.drop(columns=["Winner_A"]).to_csv(tmp_path / "test_set.csv", index=False)
    df[["Fight_ID"]].assign(Winner=1).to_csv(tmp_path / "sample_submission.csv", index=False)

    rc = cli_main(["--data-dir", str(tmp_path), "--matchup", "A_5", "B_12"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "UFC MATCHUP PREDICTION" in captured
    assert "A_5" in captured and "B_12" in captured
