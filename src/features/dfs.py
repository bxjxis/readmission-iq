"""
Run Deep Feature Synthesis (DFS) on the EntitySet.
Mirrors the featuretools workflow from A8-2.
"""

import pathlib
import featuretools as ft
import pandas as pd

FEATURE_DEFS_PATH = pathlib.Path(__file__).parents[2] / "artifacts" / "feature_defs.joblib"

AGG_PRIMITIVES = [
    "sum", "count", "min", "max", "mean", "std",
    "num_unique", "mode", "median",
]


def run_dfs(es: ft.EntitySet) -> tuple[pd.DataFrame, list]:
    """
    Run DFS on the EntitySet targeting the admissions table.
    Returns (feature_matrix, feature_definitions).
    """
    feature_matrix, feature_defs = ft.dfs(
        entityset=es,
        target_dataframe_name="admissions",
        agg_primitives=AGG_PRIMITIVES,
        trans_primitives=[],
        max_depth=2,
        verbose=True,
    )
    return feature_matrix, feature_defs


def encode_features(
    feature_matrix: pd.DataFrame,
    feature_defs: list,
) -> tuple[pd.DataFrame, list]:
    """One-hot encode categorical DFS outputs."""
    fm_enc, feat_enc = ft.encode_features(feature_matrix, feature_defs)
    return fm_enc, feat_enc


def compute_single(
    es: ft.EntitySet,
    feature_defs: list,
    admission_id: int,
) -> pd.DataFrame:
    """Compute feature matrix for a single admission using saved feature definitions."""
    fm = ft.calculate_feature_matrix(
        features=feature_defs,
        entityset=es,
        instance_ids=[admission_id],
        verbose=False,
    )
    return fm


def save_feature_defs(feature_defs: list, path: pathlib.Path = FEATURE_DEFS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ft.save_features(feature_defs, str(path))


def load_feature_defs(path: pathlib.Path = FEATURE_DEFS_PATH) -> list:
    return ft.load_features(str(path))
