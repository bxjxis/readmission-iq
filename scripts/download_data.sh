#!/usr/bin/env bash
# Download the UCI Diabetes 130-US Hospitals dataset
# Source: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008

set -e
DATA_DIR="$(dirname "$0")/../data/raw"
mkdir -p "$DATA_DIR"

echo "Downloading UCI Diabetes 130-US Hospitals dataset..."
curl -L "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip" \
     -o "$DATA_DIR/diabetes.zip"

unzip -o "$DATA_DIR/diabetes.zip" -d "$DATA_DIR"
# The zip contains diabetic_data.csv and IDs_mapping.csv
echo "Done. Files saved to $DATA_DIR"
ls "$DATA_DIR"
