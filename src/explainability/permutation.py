"""
Permutation importance using log_loss delta (A8-1 §2.1).
Works for any sklearn-compatible classifier with predict_proba.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss


def compute_permutation_importance(
    model,
    feature_names: list[str],
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 5,
    random_state: int = 42,
) -> list[dict]:
    """
    For each feature, shuffle it n_repeats times and average the log_loss increase.
    Returns list of {feature, importance} sorted descending.
    """
    rng = np.random.default_rng(random_state)

    # Baseline error
    X_df = pd.DataFrame(X, columns=feature_names)
    baseline = log_loss(y, model.predict_proba(X_df))

    importances = []
    for i, feat in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            rng.shuffle(X_perm[:, i])
            err = log_loss(y, model.predict_proba(pd.DataFrame(X_perm, columns=feature_names)))
            deltas.append(err - baseline)
        importances.append({"feature": feat, "importance": float(np.mean(deltas))})

    return sorted(importances, key=lambda d: d["importance"], reverse=True)
