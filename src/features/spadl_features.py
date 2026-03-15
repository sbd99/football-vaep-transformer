"""
Feature engineering: convert SPADL actions into model-ready feature matrices.
The original VAEP paper uses a window of the last N actions as context.
"""
import numpy as np
import pandas as pd
import socceraction.vaep.features as features


N_ACTIONS = 10  # context window size used in the original paper

FEATURE_FNS = [
    features.actiontype_onehot,
    features.result_onehot,
    features.bodypart_onehot,
    features.startlocation,
    features.endlocation,
    features.team,
    features.time,
]


def get_feature_matrix(actions: pd.DataFrame) -> pd.DataFrame:
    """
    Build the feature matrix used by the original VAEP (gradient boosting) baseline.
    Calls features.gamestates() first to produce the GameStates object that the
    socceraction feature functions expect, then concatenates all features.
    """
    game_ids = actions["match_id"].unique()
    all_features = []

    for game_id in game_ids:
        game_actions = actions[actions["match_id"] == game_id].reset_index(drop=True)
        gamestates = features.gamestates(game_actions, nb_prev_actions=N_ACTIONS)
        feat = pd.concat([fn(gamestates) for fn in FEATURE_FNS], axis=1)
        all_features.append(feat)

    return pd.concat(all_features, ignore_index=True)


def get_sequence_tensor(actions: pd.DataFrame, n_actions: int = N_ACTIONS) -> np.ndarray:
    """
    Build a 3D numpy array of shape (n_samples, n_actions, n_features) for the Transformer.
    Each sample is a window of the last n_actions leading up to the action being valued.
    Per-action features are extracted using a single-step gamestate.

    Uses numpy sliding_window_view instead of a Python loop — ~100x faster.
    """
    game_ids = actions["match_id"].unique()
    sequences = []

    for game_id in game_ids:
        game_actions = actions[actions["match_id"] == game_id].reset_index(drop=True)

        gamestates = features.gamestates(game_actions, nb_prev_actions=1)
        feat = pd.concat([fn(gamestates) for fn in FEATURE_FNS], axis=1).values.astype(np.float32)

        n_feat = feat.shape[1]
        # Pad the start with (n_actions-1) zero rows so every action gets a full window
        padded = np.vstack([np.zeros((n_actions - 1, n_feat), dtype=np.float32), feat])
        # sliding_window_view: (n_samples, 1, n_actions, n_feat) → squeeze to (n_samples, n_actions, n_feat)
        windows = np.lib.stride_tricks.sliding_window_view(padded, (n_actions, n_feat))[:, 0, :, :]
        sequences.append(windows)

    return np.concatenate(sequences, axis=0)
