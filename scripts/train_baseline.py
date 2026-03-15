#!/usr/bin/env python3
"""
Train and evaluate the XGBoost VAEP baseline.
Saves the trained model and results to outputs/.

Usage:
    python scripts/train_baseline.py
"""
import sys
import os
import json
import pickle

import numpy as np
import pandas as pd
import socceraction.vaep.labels as lab

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.loader import get_loader, get_competition_matches, load_spadl_actions
from src.features.spadl_features import get_feature_matrix
from src.models.baseline import VAEPBaseline, compute_vaep_values
from src.evaluation.metrics import summarise_model, plot_calibration, player_ratings, plot_top_players

# ── config ─────────────────────────────────────────────────────────────────────
COMPETITIONS = [
    {"competition_id": 11, "season_id": 27},  # La Liga 2015/16
    {"competition_id": 43, "season_id": 3},   # FIFA World Cup 2018
]
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_all_actions() -> pd.DataFrame:
    loader = get_loader()
    all_actions = []
    for comp in COMPETITIONS:
        print(f"  Loading competition {comp['competition_id']} season {comp['season_id']}...")
        matches = get_competition_matches(**comp, loader=loader)
        game_ids = matches["match_id"].tolist()
        print(f"    {len(game_ids)} matches found")
        actions = load_spadl_actions(game_ids, loader, matches)
        all_actions.append(actions)
    return pd.concat(all_actions, ignore_index=True)


def compute_labels_per_game(actions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute labels game-by-game to respect match boundaries."""
    all_scores, all_concedes = [], []
    for game_id in actions["match_id"].unique():
        game_actions = actions[actions["match_id"] == game_id].reset_index(drop=True)
        all_scores.append(lab.scores(game_actions, nr_actions=10))
        all_concedes.append(lab.concedes(game_actions, nr_actions=10))
    return (
        pd.concat(all_scores, ignore_index=True),
        pd.concat(all_concedes, ignore_index=True),
    )


def main():
    print("=" * 60)
    print("VAEP XGBoost Baseline")
    print("=" * 60)

    print("\n[1/5] Loading SPADL data...")
    actions = load_all_actions()
    print(f"  {len(actions):,} actions | {actions['match_id'].nunique()} games")

    print("\n[2/5] Computing features...")
    X = get_feature_matrix(actions)
    print(f"  Feature matrix shape: {X.shape}")

    print("\n[3/5] Computing labels...")
    scores_df, concedes_df = compute_labels_per_game(actions)
    n = min(len(X), len(scores_df))
    X = X.iloc[:n]
    y_scores = scores_df["scores"].values[:n]
    y_concedes = concedes_df["concedes"].values[:n]
    print(f"  Positive rate — scores: {y_scores.mean():.3f} | concedes: {y_concedes.mean():.3f}")

    print("\n[4/5] Training XGBoost baseline (80/20 temporal split)...")
    split = int(0.8 * n)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_s_train, y_s_test = y_scores[:split], y_scores[split:]
    y_c_train, y_c_test = y_concedes[:split], y_concedes[split:]

    model = VAEPBaseline()
    model.fit(X_train, y_s_train, y_c_train)

    print("\n[5/5] Evaluating...")
    p_scores, p_concedes = model.predict_proba(X_test)
    scores_m = summarise_model(y_s_test, p_scores, "XGBoost scores")
    concedes_m = summarise_model(y_c_test, p_concedes, "XGBoost concedes")

    results = {
        "model": "XGBoost baseline",
        "n_train": split,
        "n_test": n - split,
        "scores_auc": round(scores_m["auc"], 4),
        "concedes_auc": round(concedes_m["auc"], 4),
        "scores_brier": round(scores_m["brier"], 4),
        "concedes_brier": round(concedes_m["brier"], 4),
    }

    print(f"\n  Scores   — AUC: {results['scores_auc']:.4f}  Brier: {results['scores_brier']:.4f}")
    print(f"  Concedes — AUC: {results['concedes_auc']:.4f}  Brier: {results['concedes_brier']:.4f}")

    # Save model
    model_path = os.path.join(OUTPUT_DIR, "baseline_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    # Save results
    results_path = os.path.join(OUTPUT_DIR, "baseline_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # Save predictions for later comparison
    np.save(os.path.join(OUTPUT_DIR, "baseline_p_scores.npy"), p_scores)
    np.save(os.path.join(OUTPUT_DIR, "baseline_p_concedes.npy"), p_concedes)
    np.save(os.path.join(OUTPUT_DIR, "baseline_y_scores.npy"), y_s_test)
    np.save(os.path.join(OUTPUT_DIR, "baseline_y_concedes.npy"), y_c_test)

    # Calibration plot
    fig = plot_calibration({
        "Scores": (y_s_test, p_scores),
        "Concedes": (y_c_test, p_concedes),
    })
    fig.savefig(os.path.join(OUTPUT_DIR, "baseline_calibration.png"), dpi=150, bbox_inches="tight")

    print(f"\nOutputs saved to {OUTPUT_DIR}/")
    print("  baseline_model.pkl")
    print("  baseline_results.json")
    print("  baseline_calibration.png")


if __name__ == "__main__":
    main()
