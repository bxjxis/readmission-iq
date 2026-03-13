"""
Feature selection via Random Forest importance.
Mirrors the selection approach from A8-2.
"""

import json
import pathlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

FEATURE_NAMES_PATH = pathlib.Path(__file__).parents[2] / "artifacts" / "feature_names.json"


def select_top_k(
    X: pd.DataFrame,
    y: pd.Series,
    k: int = 25,
    nan_threshold: float = 0.8,
    random_state: int = 42,
) -> tuple[pd.DataFrame, list[str]]:
    """
    1. Drop columns with > nan_threshold fraction of NaN values.
    2. Impute remaining NaNs with column median.
    3. Fit a Random Forest and keep the top-k features by importance.

    Returns (X_selected, selected_feature_names).
    """
    # Drop high-NaN columns
    nan_frac = X.isna().mean()
    X = X.loc[:, nan_frac <= nan_threshold].copy()

    # Impute with median
    X = X.fillna(X.median(numeric_only=True))

    # Keep only numeric columns
    X = X.select_dtypes(include=[np.number])

    # Fit RF selector
    selector = RandomForestClassifier(
        n_estimators=400,
        n_jobs=-1,
        random_state=random_state,
    )
    selector.fit(X, y)

    importances = pd.Series(selector.feature_importances_, index=X.columns)
    top_features = importances.nlargest(k).index.tolist()

    return X[top_features], top_features


def save_feature_names(names: list[str], path: pathlib.Path = FEATURE_NAMES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(names, f, indent=2)


def load_feature_names(path: pathlib.Path = FEATURE_NAMES_PATH) -> list[str]:
    with open(path) as f:
        return json.load(f)
