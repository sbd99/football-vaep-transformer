"""
Baseline VAEP model using XGBoost — reproduces the original paper's approach.
Two separate binary classifiers: P(scores) and P(concedes).
"""
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score


DEFAULT_PARAMS = {
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "eval_metric": "logloss",
    "random_state": 42,
}


class VAEPBaseline:
    """XGBoost VAEP baseline — matches the original paper setup."""

    def __init__(self, params: dict = None):
        p = {**DEFAULT_PARAMS, **(params or {})}
        self.scores_model = XGBClassifier(**p)
        self.concedes_model = XGBClassifier(**p)

    def fit(self, X: pd.DataFrame, scores: pd.Series, concedes: pd.Series):
        self.scores_model.fit(X, scores)
        self.concedes_model.fit(X, concedes)
        return self

    def predict_proba(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        p_scores = self.scores_model.predict_proba(X)[:, 1]
        p_concedes = self.concedes_model.predict_proba(X)[:, 1]
        return p_scores, p_concedes

    def cross_val_auc(self, X: pd.DataFrame, scores: pd.Series, concedes: pd.Series, cv: int = 5):
        auc_scores = cross_val_score(self.scores_model, X, scores, cv=cv, scoring="roc_auc")
        auc_concedes = cross_val_score(self.concedes_model, X, concedes, cv=cv, scoring="roc_auc")
        return {
            "scores_auc": auc_scores.mean(),
            "concedes_auc": auc_concedes.mean(),
        }


def compute_vaep_values(
    actions: pd.DataFrame,
    p_scores_after: np.ndarray,
    p_concedes_after: np.ndarray,
    p_scores_before: np.ndarray,
    p_concedes_before: np.ndarray,
) -> pd.DataFrame:
    """
    VAEP value = delta_P(scores) - delta_P(concedes)
    Offensive value = delta_P(scores)
    Defensive value = -delta_P(concedes)
    """
    delta_scores = p_scores_after - p_scores_before
    delta_concedes = p_concedes_after - p_concedes_before

    return pd.DataFrame(
        {
            "offensive_value": delta_scores,
            "defensive_value": -delta_concedes,
            "vaep_value": delta_scores - delta_concedes,
        },
        index=actions.index,
    )
