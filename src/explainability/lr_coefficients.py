"""
Logistic Regression coefficient explanation (A8-1 Task 1 style).
Returns structured data for API/Streamlit — no matplotlib dependency.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def get_coefficients(model: LogisticRegression, feature_names: list[str]) -> list[dict]:
    """Return sorted list of {feature, coefficient} dicts."""
    coefs = model.coef_[0]
    result = pd.Series(coefs, index=feature_names).sort_values(ascending=False)
    return [{"feature": f, "coefficient": float(v)} for f, v in result.items()]


def get_prediction_effects(
    model: LogisticRegression,
    feature_names: list[str],
    x: np.ndarray,
) -> list[dict]:
    """
    Per-prediction effect = coefficient × feature_value.
    Returns sorted list of {feature, feature_value, effect} dicts.
    """
    coefs = model.coef_[0]
    effects = coefs * x
    result = (
        pd.DataFrame({"feature": feature_names, "feature_value": x, "effect": effects})
        .sort_values("effect", ascending=False)
    )
    return result.to_dict(orient="records")
