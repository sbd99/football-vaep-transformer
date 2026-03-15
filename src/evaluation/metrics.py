"""
Evaluation utilities: AUC, Brier score, calibration, and per-player VAEP ratings.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve


def summarise_model(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict:
    return {
        "label": label,
        "auc": roc_auc_score(y_true, y_pred),
        "brier": brier_score_loss(y_true, y_pred),
    }


def plot_calibration(models: dict[str, tuple[np.ndarray, np.ndarray]], n_bins: int = 10):
    """
    models: {name: (y_true, y_prob)}
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect")
    for name, (y_true, y_prob) in models.items():
        frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
        ax.plot(mean_pred, frac_pos, marker="o", label=name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration curves")
    ax.legend()
    return fig


def player_ratings(
    actions: pd.DataFrame,
    vaep_values: pd.DataFrame,
    min_actions: int = 100,
) -> pd.DataFrame:
    """
    Aggregate VAEP values per player, returning a ranked DataFrame.
    actions must have a 'player_name' and 'team_name' column.
    """
    combined = pd.concat([actions[["player_name", "team_name"]], vaep_values], axis=1)
    ratings = (
        combined.groupby(["player_name", "team_name"])
        .agg(
            total_vaep=("vaep_value", "sum"),
            offensive_value=("offensive_value", "sum"),
            defensive_value=("defensive_value", "sum"),
            n_actions=("vaep_value", "count"),
        )
        .reset_index()
    )
    ratings = ratings[ratings["n_actions"] >= min_actions]
    ratings["vaep_per_action"] = ratings["total_vaep"] / ratings["n_actions"]
    return ratings.sort_values("total_vaep", ascending=False).reset_index(drop=True)


def plot_top_players(ratings: pd.DataFrame, n: int = 20, metric: str = "total_vaep"):
    fig, ax = plt.subplots(figsize=(8, 6))
    top = ratings.head(n)
    sns.barplot(data=top, x=metric, y="player_name", ax=ax, palette="Blues_r")
    ax.set_title(f"Top {n} players by {metric}")
    ax.set_xlabel(metric)
    ax.set_ylabel("")
    return fig
