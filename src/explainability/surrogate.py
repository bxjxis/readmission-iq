"""
Global Surrogate model (A8-1 §2.3).
Trains a LogisticRegression on the predictions of a black-box model,
then returns the surrogate coefficients as the approximated explanation.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score

from src.explainability.lr_coefficients import get_coefficients


def fit_surrogate(
    black_box_model,
    X_train: pd.DataFrame,
    feature_names: list[str],
) -> tuple[LogisticRegression, float]:
    """
    Fit a LR surrogate on the black-box model's predictions.
    Returns (surrogate_model, fidelity_r2).
    """
    y_pred = black_box_model.predict(X_train)

    surrogate = LogisticRegression(solver="liblinear", max_iter=1000)
    surrogate.fit(X_train, y_pred)

    # Fidelity: how well the surrogate reproduces the black-box predictions
    surrogate_preds = surrogate.predict(X_train)
    fidelity = float(r2_score(y_pred, surrogate_preds))

    return surrogate, fidelity


def get_surrogate_explanation(
    black_box_model,
    X_train: pd.DataFrame,
    feature_names: list[str],
) -> dict:
    """
    Full surrogate pipeline: fit → extract coefficients.
    Returns dict suitable for API response.
    """
    surrogate, fidelity = fit_surrogate(black_box_model, X_train, feature_names)
    coefficients = get_coefficients(surrogate, feature_names)

    return {
        "base_model": type(black_box_model).__name__,
        "surrogate_model": "LogisticRegression",
        "r2_fidelity": fidelity,
        "coefficients": coefficients,
    }
