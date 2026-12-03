"""Unit tests for data loading, date parsing, and quality auditing."""

import pandas as pd
import pytest

from ufc_predictor.data import audit_dataset, load_dataset, safe_to_datetime


def test_safe_to_datetime_handles_mixed_formats():
    s = pd.Series(["2024-01-13", "2025-09-06 00:00:00", "1994-03-11"])
    dt = safe_to_datetime(s)
    assert list(dt.dt.strftime("%Y-%m-%d")) == ["2024-01-13", "2025-09-06", "1994-03-11"]


def test_safe_to_datetime_raises_on_invalid_date():
    s = pd.Series(["2024-01-13", "not-a-date"])
    with pytest.raises(ValueError, match="Failed to parse"):
        safe_to_datetime(s)


def test_load_dataset_sorts_chronologically(tmp_path):
    csv_path = tmp_path / "fights.csv"
    pd.DataFrame(
        {
            "Date": ["2022-05-01", "2019-01-10", "2020-07-15"],
            "Fight_ID": ["f3", "f1", "f2"],
        }
    ).to_csv(csv_path, index=False)

    df = load_dataset(csv_path, sort_chronologically=True)
    assert list(df["Fight_ID"]) == ["f1", "f2", "f3"]


def test_audit_dataset_detects_swapped_duplicates_and_zero_stats():
    df = pd.DataFrame(
        {
            "Fighter_A_Name": ["Alpha", "Beta", "Gamma"],
            "Fighter_B_Name": ["Beta", "Alpha", "Delta"],
            "Date": ["2025-09-06 00:00:00", "2025-09-06 00:00:00", "2025-09-13"],
            "Fighter_A_Wins": [0.0, 0.0, 5.0],
            "Fighter_B_Wins": [0.0, 0.0, 3.0],
            "Fighter_A_Is_Debut": [1, 1, 0],
            "Fighter_B_Is_Debut": [1, 1, 0],
            "Winner_A": [1, 0, 1],
        }
    )
    report = audit_dataset(df, name="synthetic")
    assert report.rows == 3
    assert report.swapped_pair_duplicates == 1
    assert report.zero_stat_rows == 2
    assert report.target_positive_rate == pytest.approx(2 / 3)
