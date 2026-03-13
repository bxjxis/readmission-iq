"""
Partial Dependence Plot data extraction (A8-1 §2.2).
Uses sklearn.inspection.partial_dependence to return raw numeric arrays
suitable for JSON serialization and Plotly rendering.
"""

import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence


def compute_pdp(
    model,
    X: pd.DataFrame,
    feature_name: str,
    num_points: int = 50,
) -> dict:
    """
    Compute PDP for a single numerical feature.
    Returns {feature, grid_values, pdp_values, feature_min, feature_max}.
    """
    feature_idx = list(X.columns).index(feature_name)

    pdp_result = partial_dependence(
        model,
        X=X,
        features=[feature_idx],
        grid_resolution=num_points,
        kind="average",
    )

    grid_values = pdp_result["grid_values"][0].tolist()
    pdp_values  = pdp_result["average"][0].tolist()

    return {
        "feature": feature_name,
        "grid_values": grid_values,
        "pdp_values": pdp_values,
        "feature_min": float(X[feature_name].min()),
        "feature_max": float(X[feature_name].max()),
    }
