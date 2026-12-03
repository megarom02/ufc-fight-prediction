"""Matchup prediction and JSON export for the web app."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .config import (
    BAYES_WIN_RATE_PRIOR,
    CATEGORICAL_FEATURES,
    DATE_COL,
    IGNORED_FIGHTER_METRICS,
    TARGET_COL,
)
from .data import safe_to_datetime
from .elo import EloState, add_causal_elo_features
from .features import assign_era, build_feature_frame
from .models import build_model_registry, predict_antisymmetric_proba

HUMAN_FEATURE_LABELS: dict[str, str] = {
    "Diff_Elo": "Dynamic Elo Rating",
    "Diff_SOS_Elo": "Strength of Schedule (Opp. Elo)",
    "Diff_Peak_Elo": "Career Peak Elo",
    "Diff_Bayes_Win_Rate": "Smoothed Win Rate",
    "Diff_Win_Rate": "Raw Win Rate",
    "Diff_Loss_Rate": "Loss Rate",
    "Diff_Wins": "UFC Wins",
    "Diff_Losses": "UFC Losses",
    "Diff_Total_Fights": "Total UFC Bouts",
    "Diff_Log_Total_Fights": "Log UFC Experience",
    "Diff_Experience_Years": "UFC Tenure (Years)",
    "Diff_Activity_Rate": "Fight Activity Rate",
    "Diff_Win_Streak": "Active Win Streak",
    "Diff_Lose_Streak": "Active Losing Streak",
    "Diff_Net_Streak": "Net Momentum Streak",
    "Diff_Days_Since_Last_Fight": "Days Since Last Fight",
    "Diff_Log_Layoff_Days": "Log Layoff Duration",
    "Diff_Is_Debut": "UFC Debut Status",
    "Diff_Sig_Str_Acc": "Significant Strike Accuracy",
    "Diff_Total_Str_Acc": "Total Strike Accuracy",
    "Diff_Sig_Str_Landed": "Sig. Strikes Landed / Fight",
    "Diff_Sig_Str_Attempted": "Sig. Strikes Attempted / Fight",
    "Diff_Sig_Str_Landed_Head": "Head Strikes Landed",
    "Diff_Sig_Str_Attempted_Head": "Head Strikes Attempted",
    "Diff_Sig_Str_Landed_Body": "Body Strikes Landed",
    "Diff_Sig_Str_Attempted_Body": "Body Strikes Attempted",
    "Diff_Sig_Str_Landed_Leg": "Leg Strikes Landed",
    "Diff_Sig_Str_Attempted_Leg": "Leg Strikes Attempted",
    "Diff_Sig_Str_Landed_Distance": "Distance Strikes Landed",
    "Diff_Sig_Str_Attempted_Distance": "Distance Strikes Attempted",
    "Diff_Sig_Str_Landed_Clinch": "Clinch Strikes Landed",
    "Diff_Sig_Str_Attempted_Clinch": "Clinch Strikes Attempted",
    "Diff_Sig_Str_Landed_Ground": "Ground Strikes Landed",
    "Diff_Sig_Str_Attempted_Ground": "Ground Strikes Attempted",
    "Diff_Head_Str_Share": "Head Strike Share",
    "Diff_Ground_Str_Share": "Ground Strike Share",
    "Diff_Totals_Str_Landed": "Total Strikes Landed / Fight",
    "Diff_Totals_Str_Attempted": "Total Strikes Attempted / Fight",
    "Diff_Totals_KD": "Knockdowns / Fight",
    "Diff_Totals_Sub_att": "Submission Attempts / Fight",
    "Diff_Totals_Td_Pct": "Takedown Accuracy",
    "Diff_Totals_Ctrl_Sec": "Control Time / Fight (sec)",
    "Diff_Totals_Rev": "Grappling Reversals / Fight",
}


@dataclass(frozen=True)
class FighterProfile:
    """Latest valid pre-fight/career statistical profile for a single UFC fighter."""

    name: str
    weight_class: str
    last_fight_date: str
    stats: dict[str, float]


@dataclass(frozen=True)
class FactorContribution:
    """Single feature's signed log-odds contribution favoring Fighter A (>0) or B (<0)."""

    feature: str
    label: str
    contribution: float
    value_a: float | None = None
    value_b: float | None = None


@dataclass(frozen=True)
class MatchupPrediction:
    """Outcome prediction for a head-to-head UFC matchup."""

    fighter_a: str
    fighter_b: str
    weight_class: str
    title_bout: bool
    prob_a: float
    prob_b: float
    predicted_winner: str
    confidence_label: str
    top_factors: list[FactorContribution]


def _confidence_label(prob_winner: float) -> str:
    if prob_winner < 0.54:
        return "Toss-Up"
    if prob_winner < 0.61:
        return "Slight Edge"
    if prob_winner < 0.70:
        return "Clear Favorite"
    return "Strong Favorite"


def _discover_base_metrics(df: pd.DataFrame) -> list[str]:
    return [
        c.removeprefix("Fighter_A_")
        for c in df.columns
        if c.startswith("Fighter_A_")
        and f"Fighter_B_{c.removeprefix('Fighter_A_')}" in df.columns
        and c.removeprefix("Fighter_A_") not in IGNORED_FIGHTER_METRICS
    ]


def build_fighter_profiles(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame | None = None,
    elo_state: EloState | None = None,
) -> dict[str, FighterProfile]:
    """Extract each fighter's latest valid career profile across training and test bouts.

    Corrupted all-zero late-2025 scraped rows are automatically skipped whenever a fighter
    has an earlier valid record. For fighters whose latest valid bout is in ``df_train``,
    their final bout outcome (``Winner_A``) is applied to their win/loss/streak totals so
    retired or 2023-ending fighters display their true post-bout UFC record.
    """
    base_metrics = _discover_base_metrics(df_train)
    non_debut_metrics = [m for m in base_metrics if m != "Is_Debut"]

    records: dict[str, dict[str, Any]] = {}

    def _ingest(df: pd.DataFrame, *, is_train: bool) -> None:
        if df is None or df.empty:
            return
        dates = safe_to_datetime(df[DATE_COL])
        order = np.argsort(dates.to_numpy(), kind="mergesort")
        has_target = is_train and TARGET_COL in df.columns

        for idx in order:
            row = df.iloc[idx]
            dt = dates.iloc[idx]
            wc = str(row["Weight_Class"]) if "Weight_Class" in df.columns else "Unknown"
            winner_a = int(row[TARGET_COL]) if has_target else None

            for side in ("A", "B"):
                pfx = f"Fighter_{side}_"
                name = str(row[f"{pfx}Name"]).strip()
                if not name:
                    continue
                stats = {
                    m: float(row[f"{pfx}{m}"]) if f"{pfx}{m}" in df.columns else 0.0
                    for m in base_metrics
                }
                stat_sum = sum(abs(stats[m]) for m in non_debut_metrics)
                existing = records.get(name)

                # Skip corrupted all-zero rows if the fighter already has a valid record
                if stat_sum == 0.0 and existing is not None and existing["has_nonzero"]:
                    continue

                if is_train and winner_a is not None:
                    won = (winner_a == 1) if side == "A" else (winner_a == 0)
                    # Reflect outcome of this known training bout into post-fight record
                    if "Total_Fights" in stats:
                        stats["Total_Fights"] = stats["Total_Fights"] + 1.0
                    if won:
                        if "Wins" in stats:
                            stats["Wins"] = stats["Wins"] + 1.0
                        if "Win_Streak" in stats:
                            stats["Win_Streak"] = stats["Win_Streak"] + 1.0
                        if "Lose_Streak" in stats:
                            stats["Lose_Streak"] = 0.0
                    else:
                        if "Losses" in stats:
                            stats["Losses"] = stats["Losses"] + 1.0
                        if "Lose_Streak" in stats:
                            stats["Lose_Streak"] = stats["Lose_Streak"] + 1.0
                        if "Win_Streak" in stats:
                            stats["Win_Streak"] = 0.0
                    if "Is_Debut" in stats:
                        stats["Is_Debut"] = 0.0

                records[name] = {
                    "weight_class": wc,
                    "last_fight_date": str(dt.date()),
                    "stats": stats,
                    "has_nonzero": stat_sum > 0.0 or (is_train and winner_a is not None),
                }

    _ingest(df_train, is_train=True)
    if df_test is not None:
        _ingest(df_test, is_train=False)

    profiles: dict[str, FighterProfile] = {}
    for name, info in records.items():
        stats = dict(info["stats"])
        if elo_state is not None:
            elo, sos_elo, peak_elo = elo_state.lookup(name)
            stats["Elo"] = float(elo)
            stats["SOS_Elo"] = float(sos_elo)
            stats["Peak_Elo"] = float(peak_elo)
        profiles[name] = FighterProfile(
            name=name,
            weight_class=info["weight_class"],
            last_fight_date=info["last_fight_date"],
            stats=stats,
        )

    return profiles


def build_matchup_raw_row(
    profile_a: FighterProfile,
    profile_b: FighterProfile,
    *,
    weight_class: str | None = None,
    title_bout: bool = False,
    country: str = "USA",
    continent: str = "North America",
    date: str = "2026-01-01",
) -> pd.DataFrame:
    """Build a 1-row raw bout DataFrame compatible with :func:`build_feature_frame`."""
    wc = weight_class or profile_a.weight_class or profile_b.weight_class or "Lightweight"
    row: dict[str, Any] = {
        "Fighter_A_Name": profile_a.name,
        "Fighter_B_Name": profile_b.name,
        DATE_COL: date,
        "Weight_Class": wc,
        "Title_Bout": int(title_bout),
        "Country": country,
        "Continent": continent,
    }
    all_keys = sorted(set(profile_a.stats.keys()) | set(profile_b.stats.keys()))
    for key in all_keys:
        row[f"Fighter_A_{key}"] = float(profile_a.stats.get(key, 0.0))
        row[f"Fighter_B_{key}"] = float(profile_b.stats.get(key, 0.0))
    return pd.DataFrame([row])


class MatchupPredictor:
    """Trained UFC matchup predictor with per-feature breakdown."""

    def __init__(
        self,
        model: Pipeline,
        feature_columns: list[str],
        profiles: dict[str, FighterProfile],
        elo_state: EloState,
    ) -> None:
        self.model = model
        self.feature_columns = feature_columns
        self.profiles = profiles
        self.elo_state = elo_state
        self._name_lookup = {name.lower(): name for name in profiles}

    @classmethod
    def fit_from_dataframes(
        cls,
        df_train: pd.DataFrame,
        df_test: pd.DataFrame | None = None,
        *,
        model_name: str = "Logistic Regression",
    ) -> MatchupPredictor:
        """Fit a symmetry-augmented model on ``df_train`` and index fighter profiles."""
        df_sorted = df_train.sort_values(DATE_COL, kind="mergesort").reset_index(drop=True)
        df_elo, elo_state = add_causal_elo_features(df_sorted)

        X_fwd = build_feature_frame(df_elo, swap_fighters=False, include_rate_features=True)
        X_rev = build_feature_frame(df_elo, swap_fighters=True, include_rate_features=True)
        y = df_elo[TARGET_COL].astype(int).to_numpy()

        feature_columns = list(X_fwd.columns)
        model = build_model_registry(feature_columns)[model_name]
        X_fit = pd.concat([X_fwd, X_rev], ignore_index=True)
        y_fit = np.concatenate([y, 1 - y])
        model.fit(X_fit, y_fit)

        profiles = build_fighter_profiles(df_sorted, df_test=df_test, elo_state=elo_state)
        return cls(model=model, feature_columns=feature_columns, profiles=profiles, elo_state=elo_state)

    def resolve_fighter(self, name: str) -> FighterProfile:
        """Resolve a fighter name (case-insensitive) or raise a helpful KeyError."""
        key = name.strip().lower()
        if key in self._name_lookup:
            return self.profiles[self._name_lookup[key]]
        matches = [n for n in self.profiles if key in n.lower()][:5]
        hint = f" Did you mean: {', '.join(matches)}?" if matches else ""
        raise KeyError(f"Unknown UFC fighter: {name!r}.{hint}")

    def _explain_linear(
        self,
        X_fwd: pd.DataFrame,
        X_rev: pd.DataFrame,
        top_n: int = 5,
    ) -> list[FactorContribution]:
        """Compute per-feature log-odds contributions for linear models."""
        if not isinstance(self.model, Pipeline) or "prep" not in self.model.named_steps:
            return []
        clf = self.model.named_steps.get("clf")
        if not hasattr(clf, "coef_"):
            return []

        prep = self.model.named_steps["prep"]
        z_fwd = np.asarray(prep.transform(X_fwd), dtype=float)[0]
        z_rev = np.asarray(prep.transform(X_rev), dtype=float)[0]
        coefs = np.asarray(clf.coef_, dtype=float)[0]
        out_names = list(prep.get_feature_names_out())

        # Per-feature log-odds contribution
        contribs = 0.5 * coefs * (z_fwd - z_rev)
        items: list[FactorContribution] = []
        for feat_name, c_val in zip(out_names, contribs):
            if not feat_name.startswith("Diff_") or abs(float(c_val)) < 1e-6:
                continue
            items.append(
                FactorContribution(
                    feature=feat_name,
                    label=HUMAN_FEATURE_LABELS.get(feat_name, feat_name.removeprefix("Diff_").replace("_", " ")),
                    contribution=float(c_val),
                )
            )
        items.sort(key=lambda item: abs(item.contribution), reverse=True)
        return items[:top_n]

    def predict_matchup(
        self,
        fighter_a: str,
        fighter_b: str,
        *,
        weight_class: str | None = None,
        title_bout: bool = False,
        top_n_factors: int = 5,
    ) -> MatchupPrediction:
        """Predict win probabilities and top ML factors for ``fighter_a`` vs ``fighter_b``."""
        prof_a = self.resolve_fighter(fighter_a)
        prof_b = self.resolve_fighter(fighter_b)
        wc = weight_class or prof_a.weight_class

        raw = build_matchup_raw_row(prof_a, prof_b, weight_class=wc, title_bout=title_bout)
        X_fwd = build_feature_frame(raw, swap_fighters=False, include_rate_features=True)[self.feature_columns]
        X_rev = build_feature_frame(raw, swap_fighters=True, include_rate_features=True)[self.feature_columns]

        prob_a = float(predict_antisymmetric_proba(self.model, X_fwd, X_rev)[0])
        prob_b = 1.0 - prob_a
        winner = prof_a.name if prob_a >= 0.5 else prof_b.name
        factors = self._explain_linear(X_fwd, X_rev, top_n=top_n_factors)

        return MatchupPrediction(
            fighter_a=prof_a.name,
            fighter_b=prof_b.name,
            weight_class=wc,
            title_bout=title_bout,
            prob_a=prob_a,
            prob_b=prob_b,
            predicted_winner=winner,
            confidence_label=_confidence_label(max(prob_a, prob_b)),
            top_factors=factors,
        )


def serialize_linear_model(
    predictor: MatchupPredictor,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a fitted LogisticRegression pipeline to a JSON-serializable dict."""
    prep = predictor.model.named_steps["prep"]
    clf = predictor.model.named_steps["clf"]

    num_pipe = prep.named_transformers_["num"]
    cat_pipe = prep.named_transformers_["cat"]

    num_cols = [c for c in predictor.feature_columns if c not in CATEGORICAL_FEATURES]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in predictor.feature_columns]

    num_imputer = num_pipe.named_steps["imputer"]
    scaler = num_pipe.named_steps["scaler"]
    cat_imputer = cat_pipe.named_steps["imputer"]
    encoder = cat_pipe.named_steps["encoder"]

    return {
        "schema_version": "1.0.0",
        "model_type": "logistic_regression_antisymmetric",
        "bayes_win_rate_prior": float(BAYES_WIN_RATE_PRIOR),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "num_medians": [float(v) for v in num_imputer.statistics_],
        "num_means": [float(v) for v in scaler.mean_],
        "num_scales": [float(v) for v in scaler.scale_],
        "cat_most_frequent": [str(v) for v in cat_imputer.statistics_],
        "cat_categories": [[str(v) for v in cats] for cats in encoder.categories_],
        "coef": [float(v) for v in clf.coef_[0]],
        "intercept": float(clf.intercept_[0]),
        "feature_labels": HUMAN_FEATURE_LABELS,
        "metadata": metadata or {},
    }


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0.0 else 0.0


def _compute_feature_dict(
    stats_a: dict[str, float],
    stats_b: dict[str, float],
    *,
    weight_class: str,
    title_bout: bool,
    bayes_prior: float,
    country: str = "USA",
    continent: str = "North America",
    date: str = "2026-01-01",
) -> dict[str, Any]:
    """Pure-Python feature builder mirroring both ``features.py`` and the browser ``app.js``."""
    feat: dict[str, Any] = {
        "Title_Bout": 1.0 if title_bout else 0.0,
        "Is_USA": 1.0 if country == "USA" else 0.0,
        "Weight_Class": weight_class,
        "Continent": continent,
        "Era": str(assign_era(pd.Series([date])).iloc[0]),
    }

    for k in stats_a:
        if k in stats_b and k not in IGNORED_FIGHTER_METRICS:
            feat[f"Diff_{k}"] = float(stats_a[k]) - float(stats_b[k])

    def _side_rates(s: dict[str, float]) -> dict[str, float]:
        tf = max(float(s.get("Total_Fights", 0.0)), 0.0)
        exp = max(float(s.get("Experience_Years", 0.0)), 0.5)
        layoff = max(float(s.get("Days_Since_Last_Fight", 0.0)), 0.0)
        return {
            "Win_Rate": _safe_div(float(s.get("Wins", 0.0)), tf),
            "Bayes_Win_Rate": (float(s.get("Wins", 0.0)) + 0.5 * bayes_prior) / (tf + bayes_prior),
            "Loss_Rate": _safe_div(float(s.get("Losses", 0.0)), tf),
            "Sig_Str_Acc": _safe_div(float(s.get("Sig_Str_Landed", 0.0)), float(s.get("Sig_Str_Attempted", 0.0))),
            "Total_Str_Acc": _safe_div(float(s.get("Totals_Str_Landed", 0.0)), float(s.get("Totals_Str_Attempted", 0.0))),
            "Head_Str_Share": _safe_div(float(s.get("Sig_Str_Landed_Head", 0.0)), float(s.get("Sig_Str_Landed", 0.0))),
            "Ground_Str_Share": _safe_div(float(s.get("Sig_Str_Landed_Ground", 0.0)), float(s.get("Sig_Str_Landed", 0.0))),
            "Net_Streak": float(s.get("Win_Streak", 0.0)) - float(s.get("Lose_Streak", 0.0)),
            "Activity_Rate": float(s.get("Total_Fights", 0.0)) / exp,
            "Log_Total_Fights": math.log1p(tf),
            "Log_Layoff_Days": math.log1p(layoff),
        }

    ra = _side_rates(stats_a)
    rb = _side_rates(stats_b)
    for k in ra:
        feat[f"Diff_{k}"] = ra[k] - rb[k]

    da = float(stats_a.get("Is_Debut", 0.0)) == 1.0
    db = float(stats_b.get("Is_Debut", 0.0)) == 1.0
    feat["Any_Debut"] = 1.0 if (da or db) else 0.0
    feat["Both_Debut"] = 1.0 if (da and db) else 0.0
    return feat


def score_exported_model(
    model_payload: dict[str, Any],
    stats_a: dict[str, float],
    stats_b: dict[str, float],
    *,
    weight_class: str = "Lightweight",
    title_bout: bool = False,
) -> float:
    """Reference scorer using only the exported JSON weights (mirrors browser ``app.js``)."""
    prior = float(model_payload["bayes_win_rate_prior"])

    def _single_prob(sa: dict[str, float], sb: dict[str, float]) -> float:
        feats = _compute_feature_dict(sa, sb, weight_class=weight_class, title_bout=title_bout, bayes_prior=prior)
        vec: list[float] = []
        for idx, col in enumerate(model_payload["num_cols"]):
            val = feats.get(col)
            if val is None or (isinstance(val, float) and math.isnan(val)):
                val = model_payload["num_medians"][idx]
            mean = model_payload["num_means"][idx]
            scale = model_payload["num_scales"][idx]
            vec.append((float(val) - mean) / scale if scale != 0.0 else 0.0)

        for idx, col in enumerate(model_payload["cat_cols"]):
            cval = feats.get(col)
            if cval is None or str(cval) == "":
                cval = model_payload["cat_most_frequent"][idx]
            cstr = str(cval)
            for cat in model_payload["cat_categories"][idx]:
                vec.append(1.0 if cstr == cat else 0.0)

        z = float(model_payload["intercept"]) + sum(w * x for w, x in zip(model_payload["coef"], vec))
        return 1.0 / (1.0 + math.exp(-z))

    p_fwd = _single_prob(stats_a, stats_b)
    p_rev = _single_prob(stats_b, stats_a)
    return 0.5 * (p_fwd + (1.0 - p_rev))


def export_web_bundle(
    predictor: MatchupPredictor,
    out_dir: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write model.json and fighters.json for the web app."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model_payload = serialize_linear_model(predictor, metadata=metadata)
    model_path = out_path / "model.json"
    model_path.write_text(json.dumps(model_payload, separators=(",", ":")), encoding="utf-8")

    # Determine canonical stat key ordering across all fighter profiles
    sample_prof = next(iter(predictor.profiles.values()))
    stat_keys = sorted(sample_prof.stats.keys())

    # Sort fighters by recency (last fight year desc), then Elo desc, so modern stars appear first
    ordered_profiles = sorted(
        predictor.profiles.values(),
        key=lambda p: (p.last_fight_date[:4], p.stats.get("Elo", 1500.0), p.stats.get("Total_Fights", 0.0)),
        reverse=True,
    )

    fighters_rows = [
        {
            "n": prof.name,
            "w": prof.weight_class,
            "d": prof.last_fight_date,
            "s": [round(float(prof.stats.get(k, 0.0)), 4) for k in stat_keys],
        }
        for prof in ordered_profiles
    ]

    fighters_payload = {
        "stat_keys": stat_keys,
        "count": len(fighters_rows),
        "fighters": fighters_rows,
    }
    fighters_path = out_path / "fighters.json"
    fighters_path.write_text(json.dumps(fighters_payload, separators=(",", ":")), encoding="utf-8")

    return model_path, fighters_path
