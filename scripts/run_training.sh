#!/usr/bin/env bash
# Full training pipeline: decompose → feature engineering → train → save artifacts
set -e

PROJECT_ROOT="$(dirname "$0")/.."
export PYTHONPATH="$PROJECT_ROOT"

echo "=== Step 1: Decompose flat CSV into 4 tables ==="
python "$PROJECT_ROOT/src/data/decompose.py"

echo "=== Step 2: Run DFS + feature selection + model training ==="
python "$PROJECT_ROOT/src/models/train.py"

echo "=== Training complete. Artifacts saved to $PROJECT_ROOT/artifacts/ ==="
ls "$PROJECT_ROOT/artifacts/"
