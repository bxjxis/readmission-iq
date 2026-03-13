"""
Full training pipeline:
  1. Load 4 processed CSVs
  2. Build EntitySet → run DFS → encode → select top-25 features
  3. Train LogisticRegression, GradientBoostingClassifier, RandomForestClassifier
  4. Evaluate with AUC cross-validation
  5. Save all artifacts
"""

import pathlib
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")

# Project imports
import sys
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))

from src.features.entityset import build_entityset
from src.features.dfs import run_dfs, encode_features, save_feature_defs
from src.features.selection import select_top_k, save_feature_names
from src.models.registry import save

DATA_DIR = pathlib.Path(__file__).parents[2] / "data" / "processed"
TOP_K = 25


def main():
    # ── 1. Load processed tables ─────────────────────────────────────────────
    print("Loading processed tables...")
    admissions = pd.read_csv(DATA_DIR / "admissions.csv")
    y = admissions.set_index("admission_id")["readmitted_30d"]

    # ── 2. Feature engineering ───────────────────────────────────────────────
    print("Building EntitySet...")
    es = build_entityset()

    print("Running DFS (this may take a few minutes)...")
    feature_matrix, feature_defs = run_dfs(es)

    print("Encoding categorical features...")
    feature_matrix_enc, feature_defs_enc = encode_features(feature_matrix, feature_defs)

    # Align labels with feature matrix index
    y_aligned = y.reindex(feature_matrix_enc.index).dropna()
    X_aligned = feature_matrix_enc.reindex(y_aligned.index)

    print(f"Feature matrix shape after encoding: {X_aligned.shape}")

    # ── 3. Feature selection ─────────────────────────────────────────────────
    print(f"Selecting top {TOP_K} features...")
    X_selected, feature_names = select_top_k(X_aligned, y_aligned, k=TOP_K)
    print(f"Selected features: {feature_names}")

    # ── 4. Scale ──────────────────────────────────────────────────────────────
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_selected),
        columns=feature_names,
        index=X_selected.index,
    )

    # ── 5. Train models ───────────────────────────────────────────────────────
    models = {
        "lr_model": LogisticRegression(solver="liblinear", max_iter=1000),
        "gb_model": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "rf_model": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
    }

    for name, model in models.items():
        print(f"\nTraining {name}...")
        scores = cross_val_score(model, X_scaled, y_aligned, cv=5, scoring="roc_auc", n_jobs=-1)
        print(f"  AUC: {scores.mean():.4f} ± {scores.std():.4f}")
        model.fit(X_scaled, y_aligned)
        save(model, name)
        print(f"  Saved {name}.joblib")

    # ── 6. Save supporting artifacts ──────────────────────────────────────────
    save(scaler, "scaler")
    save_feature_defs(feature_defs_enc)
    save_feature_names(feature_names)
    print("\nAll artifacts saved to artifacts/")


if __name__ == "__main__":
    main()
