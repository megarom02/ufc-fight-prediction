"""Tests for Elo ratings and zeroed-veteran stat repair."""

import pandas as pd
import pytest

from ufc_predictor.data import repair_zeroed_veteran_rows
from ufc_predictor.elo import add_causal_elo_features, attach_elo_state


def test_causal_elo_has_no_same_date_or_future_leakage():
    df = pd.DataFrame(
        {
            "Fighter_A_Name": ["Alpha", "Alpha", "Beta"],
            "Fighter_B_Name": ["Beta", "Gamma", "Gamma"],
            # First two bouts occur on the exact same date; neither may see the other's outcome
            "Date": ["2020-01-01", "2020-01-01", "2020-06-01"],
            "Winner_A": [1, 0, 1],
        }
    )

    out, state = add_causal_elo_features(df, k_factor=48.0, init_elo=1500.0)

    # On 2020-01-01 all fighters must start at 1500.0 (no intra-date leakage)
    assert out.loc[0, "Fighter_A_Elo"] == pytest.approx(1500.0)
    assert out.loc[0, "Fighter_B_Elo"] == pytest.approx(1500.0)
    assert out.loc[1, "Fighter_A_Elo"] == pytest.approx(1500.0)
    assert out.loc[1, "Fighter_B_Elo"] == pytest.approx(1500.0)

    # On 2020-06-01 Beta (lost to Alpha -> 1476) faces Gamma (beat Alpha -> 1524)
    assert out.loc[2, "Fighter_A_Elo"] == pytest.approx(1476.0)
    assert out.loc[2, "Fighter_B_Elo"] == pytest.approx(1524.0)
    assert out.loc[2, "Fighter_A_SOS_Elo"] == pytest.approx(1500.0)
    assert out.loc[2, "Fighter_B_SOS_Elo"] == pytest.approx(1500.0)

    # Post-training state carries forward cleanly to unseen future bouts
    future = pd.DataFrame(
        {
            "Fighter_A_Name": ["Gamma"],
            "Fighter_B_Name": ["Newcomer"],
            "Date": ["2021-01-01"],
        }
    )
    fut_elo = attach_elo_state(future, state)
    assert fut_elo.loc[0, "Fighter_A_Elo"] == pytest.approx(state.ratings["Gamma"])
    assert fut_elo.loc[0, "Fighter_B_Elo"] == pytest.approx(1500.0)


def test_causal_elo_is_invariant_to_input_row_order():
    df = pd.DataFrame(
        {
            "Fighter_A_Name": ["A", "B", "A"],
            "Fighter_B_Name": ["B", "C", "C"],
            "Date": ["2020-01-01", "2020-03-01", "2020-05-01"],
            "Winner_A": [1, 1, 0],
        }
    )
    ordered, state_ord = add_causal_elo_features(df)
    shuffled_in = df.iloc[[2, 0, 1]].reset_index(drop=True)
    shuffled, state_shuf = add_causal_elo_features(shuffled_in)

    assert state_ord.ratings == pytest.approx(state_shuf.ratings)
    # Row 0 of shuffled corresponds to row 2 of ordered
    assert shuffled.loc[0, "Fighter_A_Elo"] == pytest.approx(ordered.loc[2, "Fighter_A_Elo"])
    assert shuffled.loc[0, "Fighter_B_Elo"] == pytest.approx(ordered.loc[2, "Fighter_B_Elo"])


def test_repair_zeroed_veteran_rows_restores_veterans_and_keeps_debutants():
    history = pd.DataFrame(
        {
            "Fighter_A_Name": ["Veteran"],
            "Fighter_B_Name": ["OtherVet"],
            "Date": ["2023-10-01"],
            "Fighter_A_Wins": [9.0],
            "Fighter_B_Wins": [5.0],
            "Fighter_A_Total_Fights": [10.0],
            "Fighter_B_Total_Fights": [7.0],
            "Fighter_A_Is_Debut": [0],
            "Fighter_B_Is_Debut": [0],
        }
    )
    future = pd.DataFrame(
        {
            "Fighter_A_Name": ["Veteran"],
            "Fighter_B_Name": ["TrueDebutant"],
            "Date": ["2025-10-04 00:00:00"],
            "Fighter_A_Wins": [0.0],
            "Fighter_B_Wins": [0.0],
            "Fighter_A_Total_Fights": [0.0],
            "Fighter_B_Total_Fights": [0.0],
            "Fighter_A_Is_Debut": [1],
            "Fighter_B_Is_Debut": [1],
        }
    )

    repaired, count = repair_zeroed_veteran_rows(future, history)
    assert count == 1
    assert repaired.loc[0, "Fighter_A_Wins"] == pytest.approx(9.0)
    assert repaired.loc[0, "Fighter_A_Total_Fights"] == pytest.approx(10.0)
    assert repaired.loc[0, "Fighter_A_Is_Debut"] == 0
    # Genuine debutant remains untouched
    assert repaired.loc[0, "Fighter_B_Wins"] == pytest.approx(0.0)
    assert repaired.loc[0, "Fighter_B_Is_Debut"] == 1
