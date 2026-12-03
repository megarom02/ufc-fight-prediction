"""Pre-fight Elo and opponent strength-of-schedule ratings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DATE_COL, ELO_INIT, ELO_K_FACTOR, ELO_SCALE, TARGET_COL
from .data import safe_to_datetime

ELO_METRIC_NAMES = ("Elo", "SOS_Elo", "Peak_Elo")


@dataclass(frozen=True)
class EloState:
    """Post-training fighter Elo ratings, peak ratings, and strength-of-schedule state."""

    ratings: dict[str, float]
    peaks: dict[str, float]
    sos_means: dict[str, float]
    bout_counts: dict[str, int]
    init_elo: float = ELO_INIT
    k_factor: float = ELO_K_FACTOR

    def lookup(self, fighter_name: str) -> tuple[float, float, float]:
        """Return ``(elo, sos_elo, peak_elo)`` for a fighter, defaulting to ``init_elo``."""
        key = str(fighter_name)
        return (
            self.ratings.get(key, self.init_elo),
            self.sos_means.get(key, self.init_elo),
            self.peaks.get(key, self.init_elo),
        )


def add_causal_elo_features(
    df_train: pd.DataFrame,
    *,
    k_factor: float = ELO_K_FACTOR,
    init_elo: float = ELO_INIT,
    scale: float = ELO_SCALE,
) -> tuple[pd.DataFrame, EloState]:
    """Compute pre-fight Elo, opponent average Elo (SOS), and peak Elo by event date."""
    if not {"Fighter_A_Name", "Fighter_B_Name", DATE_COL, TARGET_COL}.issubset(df_train.columns):
        empty = EloState(
            ratings={}, peaks={}, sos_means={}, bout_counts={}, init_elo=init_elo, k_factor=k_factor
        )
        return df_train.copy(), empty

    work = df_train.copy()
    dates = safe_to_datetime(work[DATE_COL])
    order = np.argsort(dates.to_numpy(), kind="mergesort")

    n = len(work)
    elo_a = np.full(n, init_elo, dtype=float)
    elo_b = np.full(n, init_elo, dtype=float)
    sos_a = np.full(n, init_elo, dtype=float)
    sos_b = np.full(n, init_elo, dtype=float)
    peak_a = np.full(n, init_elo, dtype=float)
    peak_b = np.full(n, init_elo, dtype=float)

    ratings: dict[str, float] = {}
    peaks: dict[str, float] = {}
    opp_elos: dict[str, list[float]] = {}

    dates_arr = dates.to_numpy()
    a_names = work["Fighter_A_Name"].astype(str).to_numpy()
    b_names = work["Fighter_B_Name"].astype(str).to_numpy()
    winners = work[TARGET_COL].astype(int).to_numpy()

    pos = 0
    while pos < n:
        batch_date = dates_arr[order[pos]]
        end = pos
        while end < n and dates_arr[order[end]] == batch_date:
            end += 1

        batch_indices = order[pos:end]

        # 1. Read strictly pre-fight state for every bout on this event date
        for idx in batch_indices:
            fa, fb = a_names[idx], b_names[idx]
            elo_a[idx] = ratings.get(fa, init_elo)
            elo_b[idx] = ratings.get(fb, init_elo)
            peak_a[idx] = peaks.get(fa, init_elo)
            peak_b[idx] = peaks.get(fb, init_elo)
            sos_a[idx] = float(np.mean(opp_elos[fa])) if opp_elos.get(fa) else init_elo
            sos_b[idx] = float(np.mean(opp_elos[fb])) if opp_elos.get(fb) else init_elo

        # 2. Apply post-fight Elo updates AFTER the entire date batch is scored
        for idx in batch_indices:
            fa, fb = a_names[idx], b_names[idx]
            ra, rb = elo_a[idx], elo_b[idx]
            expected_a = 1.0 / (1.0 + 10.0 ** ((rb - ra) / scale))
            actual_a = float(winners[idx])

            new_ra = ra + k_factor * (actual_a - expected_a)
            new_rb = rb + k_factor * ((1.0 - actual_a) - (1.0 - expected_a))

            ratings[fa] = new_ra
            ratings[fb] = new_rb
            peaks[fa] = max(peaks.get(fa, init_elo), new_ra)
            peaks[fb] = max(peaks.get(fb, init_elo), new_rb)
            opp_elos.setdefault(fa, []).append(rb)
            opp_elos.setdefault(fb, []).append(ra)

        pos = end

    work["Fighter_A_Elo"] = elo_a
    work["Fighter_B_Elo"] = elo_b
    work["Fighter_A_SOS_Elo"] = sos_a
    work["Fighter_B_SOS_Elo"] = sos_b
    work["Fighter_A_Peak_Elo"] = peak_a
    work["Fighter_B_Peak_Elo"] = peak_b

    state = EloState(
        ratings=ratings,
        peaks=peaks,
        sos_means={name: float(np.mean(vals)) for name, vals in opp_elos.items() if vals},
        bout_counts={name: len(vals) for name, vals in opp_elos.items()},
        init_elo=init_elo,
        k_factor=k_factor,
    )
    return work, state


def attach_elo_state(df_future: pd.DataFrame, state: EloState) -> pd.DataFrame:
    """Attach frozen post-training Elo, SOS, and Peak Elo ratings to unseen/future bouts."""
    work = df_future.copy()
    if not {"Fighter_A_Name", "Fighter_B_Name"}.issubset(work.columns):
        return work

    a_triples = [state.lookup(name) for name in work["Fighter_A_Name"]]
    b_triples = [state.lookup(name) for name in work["Fighter_B_Name"]]

    work["Fighter_A_Elo"] = [t[0] for t in a_triples]
    work["Fighter_A_SOS_Elo"] = [t[1] for t in a_triples]
    work["Fighter_A_Peak_Elo"] = [t[2] for t in a_triples]
    work["Fighter_B_Elo"] = [t[0] for t in b_triples]
    work["Fighter_B_SOS_Elo"] = [t[1] for t in b_triples]
    work["Fighter_B_Peak_Elo"] = [t[2] for t in b_triples]
    return work
