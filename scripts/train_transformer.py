#!/usr/bin/env python3
"""
Train and evaluate the Transformer VAEP model.
Saves the trained model, history and results to outputs/.

Usage:
    python scripts/train_transformer.py
"""
import sys
import os
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import socceraction.vaep.labels as lab

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.loader import get_loader, get_competition_matches, load_spadl_actions
from src.features.spadl_features import get_sequence_tensor
from src.models.transformer import VAEPTransformer, VAEPTransformerTrainer, ActionSequenceDataset
from src.evaluation.metrics import summarise_model, plot_calibration

# ── config ─────────────────────────────────────────────────────────────────────
COMPETITIONS = [
    {"competition_id": 11, "season_id": 27},  # La Liga 2015/16
    {"competition_id": 43, "season_id": 3},   # FIFA World Cup 2018
]
EPOCHS = 20
BATCH_SIZE = 256
LR = 1e-3
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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


def get_test_predictions(model: VAEPTransformer, loader: DataLoader, device: str):
    model.eval()
    all_p_s, all_p_c = [], []
    with torch.no_grad():
        for X_batch, _, _ in loader:
            p_s, p_c = model(X_batch.to(device))
            all_p_s.append(p_s.cpu().numpy())
            all_p_c.append(p_c.cpu().numpy())
    return np.concatenate(all_p_s), np.concatenate(all_p_c)


def main():
    print("=" * 60)
    print(f"VAEP Transformer  (device: {DEVICE})")
    print("=" * 60)

    print("\n[1/5] Loading SPADL data...")
    actions = load_all_actions()
    print(f"  {len(actions):,} actions | {actions['match_id'].nunique()} games")

    print("\n[2/5] Building sequence tensors...")
    X = get_sequence_tensor(actions)
    print(f"  Tensor shape: {X.shape}")

    print("\n[3/5] Computing labels...")
    scores_df, concedes_df = compute_labels_per_game(actions)
    n = min(len(X), len(scores_df))
    X = X[:n]
    y_scores = scores_df["scores"].values[:n].astype(np.float32)
    y_concedes = concedes_df["concedes"].values[:n].astype(np.float32)
    print(f"  Positive rate — scores: {y_scores.mean():.3f} | concedes: {y_concedes.mean():.3f}")

    print("\n[4/5] Training Transformer (60/20/20 temporal split)...")
    n_train = int(0.6 * n)
    n_val = int(0.8 * n)

    train_ds = ActionSequenceDataset(X[:n_train], y_scores[:n_train], y_concedes[:n_train])
    val_ds = ActionSequenceDataset(X[n_train:n_val], y_scores[n_train:n_val], y_concedes[n_train:n_val])
    test_ds = ActionSequenceDataset(X[n_val:], y_scores[n_val:], y_concedes[n_val:])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    input_dim = X.shape[2]
    model = VAEPTransformer(input_dim=input_dim)
    trainer = VAEPTransformerTrainer(model, lr=LR, device=DEVICE)

    print(f"  input_dim={input_dim}  d_model=64  layers=2  heads=4")
    print(f"  train={len(train_ds):,}  val={len(val_ds):,}  test={len(test_ds):,}\n")

    history = trainer.fit(train_loader, val_loader, epochs=EPOCHS)

    print("\n[5/5] Evaluating on test set...")
    p_scores, p_concedes = get_test_predictions(model, test_loader, DEVICE)
    y_s_test = y_scores[n_val:]
    y_c_test = y_concedes[n_val:]

    scores_m = summarise_model(y_s_test, p_scores, "Transformer scores")
    concedes_m = summarise_model(y_c_test, p_concedes, "Transformer concedes")

    results = {
        "model": "Transformer",
        "n_train": n_train,
        "n_val": n_val - n_train,
        "n_test": n - n_val,
        "epochs": EPOCHS,
        "scores_auc": round(scores_m["auc"], 4),
        "concedes_auc": round(concedes_m["auc"], 4),
        "scores_brier": round(scores_m["brier"], 4),
        "concedes_brier": round(concedes_m["brier"], 4),
        "history": history,
    }

    print(f"\n  Scores   — AUC: {results['scores_auc']:.4f}  Brier: {results['scores_brier']:.4f}")
    print(f"  Concedes — AUC: {results['concedes_auc']:.4f}  Brier: {results['concedes_brier']:.4f}")

    # Save model
    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "transformer_model.pt"))
    torch.save(
        {"input_dim": input_dim, "d_model": 64, "nhead": 4, "num_layers": 2},
        os.path.join(OUTPUT_DIR, "transformer_config.pt"),
    )

    # Save results
    with open(os.path.join(OUTPUT_DIR, "transformer_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Save predictions for comparison notebook
    np.save(os.path.join(OUTPUT_DIR, "transformer_p_scores.npy"), p_scores)
    np.save(os.path.join(OUTPUT_DIR, "transformer_p_concedes.npy"), p_concedes)
    np.save(os.path.join(OUTPUT_DIR, "transformer_y_scores.npy"), y_s_test)
    np.save(os.path.join(OUTPUT_DIR, "transformer_y_concedes.npy"), y_c_test)

    # Calibration plot
    fig = plot_calibration({
        "Scores": (y_s_test, p_scores),
        "Concedes": (y_c_test, p_concedes),
    })
    fig.savefig(os.path.join(OUTPUT_DIR, "transformer_calibration.png"), dpi=150, bbox_inches="tight")

    print(f"\nOutputs saved to {OUTPUT_DIR}/")
    print("  transformer_model.pt")
    print("  transformer_config.pt")
    print("  transformer_results.json")
    print("  transformer_calibration.png")


if __name__ == "__main__":
    main()
