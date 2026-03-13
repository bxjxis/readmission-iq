"""
Save and load model artifacts with joblib.
"""

import pathlib
import joblib

ARTIFACTS_DIR = pathlib.Path(__file__).parents[2] / "artifacts"


def save(obj, name: str, artifacts_dir: pathlib.Path = ARTIFACTS_DIR) -> pathlib.Path:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    path = artifacts_dir / f"{name}.joblib"
    joblib.dump(obj, path)
    return path


def load(name: str, artifacts_dir: pathlib.Path = ARTIFACTS_DIR):
    path = artifacts_dir / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Artifact '{name}' not found at {path}. "
            "Run scripts/run_training.sh first."
        )
    return joblib.load(path)
