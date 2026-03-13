"""
SHAP TreeExplainer wrapper (A8-1 §3.1).
Handles the list-vs-array return format difference across SHAP versions.
"""

import numpy as np
import pandas as pd
import shap


def build_explainer(tree_model) -> shap.TreeExplainer:
    return shap.TreeExplainer(tree_model)


def explain_instance(
    explainer: shap.TreeExplainer,
    x: pd.DataFrame,
    feature_names: list[str],
    top_k: int | None = None,
) -> dict:
    """
    Compute SHAP values for a single row x (shape 1 × n_features).
    Returns {expected_value, shap_values: [{feature, value, shap}], ...}

    Handles both old SHAP API (returns list) and new API (returns ndarray).
    """
    shap_values = explainer.shap_values(x)

    # Version guard (same pattern fixed in A8-1)
    if isinstance(shap_values, list):
        sv = shap_values[1][0]       # old API: [class_0, class_1][positive_class][row_0]
        ev = float(explainer.expected_value[1])
    else:
        sv = shap_values[0]          # new API: single array, positive class, row_0
        ev = float(
            explainer.expected_value[1]
            if hasattr(explainer.expected_value, "__len__")
            else explainer.expected_value
        )

    feature_values = x.iloc[0].tolist()

    contributions = [
        {
            "feature": feature_names[i],
            "value": float(feature_values[i]),
            "shap": float(sv[i]),
        }
        for i in range(len(feature_names))
    ]

    # Sort by absolute SHAP value descending
    contributions.sort(key=lambda d: abs(d["shap"]), reverse=True)
    if top_k:
        contributions = contributions[:top_k]

    return {
        "expected_value": ev,
        "base_probability": float(1 / (1 + np.exp(-ev))),   # sigmoid
        "shap_values": contributions,
    }
