"""CLI for benchmarking models, predicting matchups, and exporting web app data."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .config import DEFAULT_ASSETS_DIR, DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, N_SPLITS, TARGET_COL
from .data import audit_dataset, load_dataset, repair_zeroed_veteran_rows
from .elo import add_causal_elo_features, attach_elo_state
from .evaluation import compute_temporal_permutation_importance, run_time_series_cv
from .features import build_feature_frame
from .inference import MatchupPredictor, export_web_bundle
from .models import build_model_registry, predict_antisymmetric_proba
from .plots import (
    plot_era_and_target_shift,
    plot_fold_stability,
    plot_model_comparison,
    plot_permutation_importance,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ufc-predict",
        description="UFC fight outcome prediction CLI.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory with train_set.csv, test_set.csv, sample_submission.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for submission.csv and cv_results.json",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=DEFAULT_ASSETS_DIR,
        help="Directory for generated charts",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=N_SPLITS,
        help="Number of chronological TimeSeriesSplit folds",
    )
    parser.add_argument(
        "--no-symmetry",
        action="store_true",
        help="Disable fighter-swap symmetry augmentation",
    )
    parser.add_argument(
        "--no-elo",
        action="store_true",
        help="Disable Elo and opponent Elo features",
    )
    parser.add_argument(
        "--generate-plots",
        action="store_true",
        help="Save evaluation charts into --assets-dir",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Only run data quality audit without training",
    )
    parser.add_argument(
        "--matchup",
        nargs=2,
        metavar=("FIGHTER_A", "FIGHTER_B"),
        help="Predict a head-to-head UFC matchup (e.g. --matchup 'Islam Makhachev' 'Ilia Topuria')",
    )
    parser.add_argument(
        "--title-bout",
        action="store_true",
        help="Flag the --matchup prediction as a 5-round championship bout",
    )
    parser.add_argument(
        "--export-web",
        type=Path,
        default=None,
        help="Export model.json and fighters.json for the web app (e.g. docs/data)",
    )
    return parser.parse_args(argv)


def _run_matchup_cli(args: argparse.Namespace, df_train: pd.DataFrame, df_test: pd.DataFrame) -> int:
    predictor = MatchupPredictor.fit_from_dataframes(df_train, df_test=df_test)
    pred = predictor.predict_matchup(
        args.matchup[0],
        args.matchup[1],
        title_bout=args.title_bout,
    )
    print("\n=== UFC MATCHUP PREDICTION ===")
    print(f"  Red Corner (A) : {pred.fighter_a}")
    print(f"  Blue Corner (B): {pred.fighter_b}")
    print(f"  Division       : {pred.weight_class}{' (Title Bout)' if pred.title_bout else ''}")
    print(f"  Win Prob (A)   : {pred.prob_a * 100:.2f}%")
    print(f"  Win Prob (B)   : {pred.prob_b * 100:.2f}%")
    print(f"  Predicted Win  : {pred.predicted_winner} [{pred.confidence_label}]")
    if pred.top_factors:
        print("\n  Top ML Drivers (log-odds contribution):")
        for factor in pred.top_factors:
            fav = pred.fighter_a if factor.contribution > 0 else pred.fighter_b
            sign = "+" if factor.contribution > 0 else "-"
            print(f"    {factor.label:32s} {sign}{abs(factor.contribution):.4f}  -> {fav}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_path = args.data_dir / "train_set.csv"
    test_path = args.data_dir / "test_set.csv"
    sample_sub_path = args.data_dir / "sample_submission.csv"

    df_train = load_dataset(train_path, sort_chronologically=True)
    df_test = load_dataset(test_path, sort_chronologically=False)

    if args.matchup:
        return _run_matchup_cli(args, df_train, df_test)

    train_audit = audit_dataset(df_train, name="train_set.csv")
    test_audit = audit_dataset(df_test, name="test_set.csv")

    print("=== DATA AUDIT ===")
    for rep in (train_audit, test_audit):
        print(
            f"  {rep.name:14s} | rows={rep.rows:4d} cols={rep.cols:2d} | "
            f"dates={rep.date_min}..{rep.date_max} | missing={rep.missing_values} | "
            f"swapped_dups={rep.swapped_pair_duplicates} | zero_stat_rows={rep.zero_stat_rows}"
        )

    if args.audit_only:
        return 0

    use_symmetry = not args.no_symmetry
    include_elo = not args.no_elo
    print(
        f"\n=== RUNNING {args.n_splits}-FOLD TIME-SERIES CV "
        f"(symmetry={use_symmetry}, elo={include_elo}) ==="
    )
    bundle = run_time_series_cv(
        df_train,
        n_splits=args.n_splits,
        use_symmetry=use_symmetry,
        include_elo=include_elo,
    )
    print(
        bundle.summary[
            [
                "Model",
                "ROC_AUC_mean",
                "ROC_AUC_std",
                "Accuracy_mean",
                "Accuracy_std",
                "Macro_F1_mean",
                "Log_Loss_mean",
                "Brier_mean",
            ]
        ].to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )
    print(f"\nSelected best model (by ROC-AUC): {bundle.best_model_name}")

    # Optionally run ablation without symmetry when generating comparison charts
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ablation_summary = None
    if args.generate_plots:
        print("\n=== RUNNING ABLATION (symmetry=False) FOR COMPARISON CHARTS ===")
        bundle_nosym = run_time_series_cv(
            df_train,
            n_splits=args.n_splits,
            use_symmetry=False,
            include_elo=include_elo,
        )
        ablation_summary = bundle_nosym.summary

        print("=== COMPUTING FOLD-5 PERMUTATION IMPORTANCE ===")
        imp_df = compute_temporal_permutation_importance(
            df_train,
            model_name=bundle.best_model_name,
            n_splits=args.n_splits,
            use_symmetry=use_symmetry,
            include_elo=include_elo,
            n_repeats=15,
        )
        plot_era_and_target_shift(df_train, args.assets_dir / "class_and_era_distribution.png")
        plot_model_comparison(bundle.summary, bundle_nosym.summary, args.assets_dir / "model_comparison.png")
        plot_fold_stability(bundle.fold_results, bundle.fold_metadata, args.assets_dir / "fold_stability.png")
        plot_permutation_importance(imp_df, args.assets_dir / "feature_importance.png", top_n=15)
        imp_df.to_csv(args.output_dir / "feature_importance.csv", index=False)
        print(f"Saved 4 charts to {args.assets_dir}/")

    # Repair corrupted late-2025 all-zero veteran slots in test_set.csv before test inference
    df_test_clean, repaired_slots = repair_zeroed_veteran_rows(df_test, df_train)
    if repaired_slots > 0:
        print(f"\nRepaired {repaired_slots} corrupted zero-stat veteran slots in test_set.csv")

    # Fit selected best model on full training set and generate test predictions
    if include_elo:
        df_train_full, elo_state = add_causal_elo_features(df_train)
        df_test_full = attach_elo_state(df_test_clean, elo_state)
    else:
        df_train_full = df_train
        df_test_full = df_test_clean

    X_full_fwd = build_feature_frame(df_train_full, swap_fighters=False, include_rate_features=True)
    X_full_rev = build_feature_frame(df_train_full, swap_fighters=True, include_rate_features=True)
    y_full = df_train_full[TARGET_COL].astype(int).to_numpy()

    best_model = build_model_registry(list(X_full_fwd.columns))[bundle.best_model_name]
    if use_symmetry:
        X_fit = pd.concat([X_full_fwd, X_full_rev], ignore_index=True)
        y_fit = np.concatenate([y_full, 1 - y_full])
    else:
        X_fit = X_full_fwd
        y_fit = y_full
    best_model.fit(X_fit, y_fit)

    X_test_fwd = build_feature_frame(df_test_full, swap_fighters=False, include_rate_features=True)
    X_test_rev = build_feature_frame(df_test_full, swap_fighters=True, include_rate_features=True)
    test_proba = predict_antisymmetric_proba(
        best_model, X_test_fwd, X_test_rev if use_symmetry else None
    )
    test_pred = (test_proba >= 0.5).astype(int)

    sub = pd.read_csv(sample_sub_path)
    target_col = next((c for c in sub.columns if "winner" in c.lower()), sub.columns[-1])
    sub[target_col] = test_pred
    sub_path = args.output_dir / "submission.csv"
    sub.to_csv(sub_path, index=False)

    # Save predicted probabilities alongside binary predictions
    prob_sub = sub.copy()
    prob_sub["Win_Probability_A"] = np.round(test_proba, 4)
    prob_sub.to_csv(args.output_dir / "submission_with_probabilities.csv", index=False)

    # Persist machine-readable CV results
    payload = {
        "version": __version__,
        "best_model": bundle.best_model_name,
        "use_symmetry": use_symmetry,
        "include_elo": include_elo,
        "repaired_test_veteran_slots": repaired_slots,
        "n_splits": args.n_splits,
        "audits": {
            "train": asdict(train_audit),
            "test": asdict(test_audit),
        },
        "fold_metadata": bundle.fold_metadata,
        "summary": bundle.summary.to_dict(orient="records"),
        "fold_results": bundle.fold_results.to_dict(orient="records"),
    }
    if ablation_summary is not None:
        payload["summary_without_symmetry"] = ablation_summary.to_dict(orient="records")

    results_path = args.output_dir / "cv_results.json"
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Export model and fighter data for the web app if requested
    if args.export_web is not None:
        lr_row = bundle.summary[bundle.summary["Model"] == "Logistic Regression"].iloc[0]
        f5_lr = bundle.fold_results[
            (bundle.fold_results["Model"] == "Logistic Regression")
            & (bundle.fold_results["Fold"] == args.n_splits)
        ].iloc[0]
        web_meta = {
            "version": __version__,
            "model_name": "Logistic Regression",
            "training_bouts": int(len(df_train)),
            "total_bouts": int(len(df_train) + len(df_test)),
            "train_date_range": f"{train_audit.date_min} to {train_audit.date_max}",
            "roster_date_range": f"{train_audit.date_min} to {test_audit.date_max}",
            "cv_roc_auc": round(float(lr_row["ROC_AUC_mean"]), 4),
            "cv_accuracy": round(float(lr_row["Accuracy_mean"]), 4),
            "cv_log_loss": round(float(lr_row["Log_Loss_mean"]), 4),
            "cv_brier": round(float(lr_row["Brier_mean"]), 4),
            "fold5_roc_auc": round(float(f5_lr["ROC_AUC"]), 4),
            "fold5_accuracy": round(float(f5_lr["Accuracy"]), 4),
        }
        web_predictor = MatchupPredictor.fit_from_dataframes(
            df_train, df_test=df_test, model_name="Logistic Regression"
        )
        m_path, f_path = export_web_bundle(web_predictor, args.export_web, metadata=web_meta)
        print(f"Exported web ML bundle -> {m_path} & {f_path}")

    print(f"\nSaved submission -> {sub_path} (predicted Fighter A wins: {int(test_pred.sum())}/{len(test_pred)})")
    print(f"Saved metrics    -> {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
