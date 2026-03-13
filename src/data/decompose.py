"""
Decompose the UCI Diabetes 130-US Hospitals flat CSV into 4 normalized tables:
  patients.csv, admissions.csv, diagnoses.csv, medications.csv
"""

import pathlib
import numpy as np
import pandas as pd

RAW_PATH = pathlib.Path(__file__).parents[2] / "data" / "raw" / "diabetic_data.csv"
OUT_DIR  = pathlib.Path(__file__).parents[2] / "data" / "processed"

MEDICATION_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]

# ICD-9 chapter mapping (code range → category name)
ICD9_CHAPTERS = [
    (range(1,   140),  "Infectious"),
    (range(140, 240),  "Neoplasms"),
    (range(240, 280),  "Endocrine"),
    (range(280, 290),  "Blood"),
    (range(290, 320),  "Mental"),
    (range(320, 390),  "Nervous"),
    (range(390, 460),  "Circulatory"),
    (range(460, 520),  "Respiratory"),
    (range(520, 580),  "Digestive"),
    (range(580, 630),  "Genitourinary"),
    (range(630, 680),  "Pregnancy"),
    (range(680, 710),  "Skin"),
    (range(710, 740),  "Musculoskeletal"),
    (range(740, 760),  "Congenital"),
    (range(760, 780),  "Perinatal"),
    (range(780, 800),  "Symptoms"),
    (range(800, 1000), "Injury"),
]


def _icd9_category(code: str) -> str:
    if pd.isna(code) or code in ("?", ""):
        return "Unknown"
    code = str(code).strip()
    # V and E codes
    if code.startswith("V"):
        return "Supplementary_V"
    if code.startswith("E"):
        return "Supplementary_E"
    try:
        numeric = int(float(code.split(".")[0]))
    except ValueError:
        return "Unknown"
    # Diabetes sub-classification
    if 250 <= numeric <= 250:
        return "Diabetes"
    for chapter_range, name in ICD9_CHAPTERS:
        if numeric in chapter_range:
            return name
    return "Other"


def run(raw_path: pathlib.Path = RAW_PATH, out_dir: pathlib.Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {raw_path} ...")
    df = pd.read_csv(raw_path, na_values="?", low_memory=False)
    print(f"  Raw shape: {df.shape}")

    # Synthetic admission_id (row index, 0-based)
    df = df.reset_index(drop=True)
    df.index.name = "admission_id"
    df = df.reset_index()

    # --- Binary target: 30-day readmission ---
    df["readmitted_30d"] = (df["readmitted"] == "<30").astype(int)

    # ── Table 1: patients ────────────────────────────────────────────────────
    patient_cols = ["patient_nbr", "race", "gender", "age", "weight"]
    patients = (
        df[patient_cols]
        .drop_duplicates(subset="patient_nbr", keep="last")
        .reset_index(drop=True)
    )
    patients.to_csv(out_dir / "patients.csv", index=False)
    print(f"  patients.csv:    {patients.shape}")

    # ── Table 2: admissions ──────────────────────────────────────────────────
    admission_cols = [
        "admission_id", "patient_nbr",
        "admission_type_id", "discharge_disposition_id", "admission_source_id",
        "time_in_hospital", "payer_code", "medical_specialty",
        "num_lab_procedures", "num_procedures", "num_medications",
        "number_outpatient", "number_emergency", "number_inpatient",
        "number_diagnoses", "max_glu_serum", "A1Cresult",
        "change", "diabetesMed",
        "readmitted_30d",
    ]
    admissions = df[admission_cols].copy()
    admissions.to_csv(out_dir / "admissions.csv", index=False)
    print(f"  admissions.csv:  {admissions.shape}")

    # ── Table 3: diagnoses ───────────────────────────────────────────────────
    diag_df = df[["admission_id", "diag_1", "diag_2", "diag_3"]].copy()
    diag_long = diag_df.melt(
        id_vars="admission_id",
        value_vars=["diag_1", "diag_2", "diag_3"],
        var_name="diagnosis_rank_label",
        value_name="icd9_code",
    )
    diag_long = diag_long.dropna(subset=["icd9_code"])
    diag_long["diagnosis_rank"] = diag_long["diagnosis_rank_label"].map(
        {"diag_1": 1, "diag_2": 2, "diag_3": 3}
    )
    diag_long["diagnosis_category"] = diag_long["icd9_code"].apply(_icd9_category)
    diagnoses = (
        diag_long[["admission_id", "diagnosis_rank", "icd9_code", "diagnosis_category"]]
        .reset_index(drop=True)
    )
    diagnoses.index.name = "diagnosis_id"
    diagnoses = diagnoses.reset_index()
    diagnoses.to_csv(out_dir / "diagnoses.csv", index=False)
    print(f"  diagnoses.csv:   {diagnoses.shape}")

    # ── Table 4: medications ─────────────────────────────────────────────────
    med_df = df[["admission_id"] + MEDICATION_COLS].copy()
    med_long = med_df.melt(
        id_vars="admission_id",
        value_vars=MEDICATION_COLS,
        var_name="drug_name",
        value_name="dosage_change",
    )
    # Keep only rows where medication was active
    medications = (
        med_long[med_long["dosage_change"] != "No"]
        .dropna(subset=["dosage_change"])
        .reset_index(drop=True)
    )
    medications.index.name = "medication_id"
    medications = medications.reset_index()
    medications.to_csv(out_dir / "medications.csv", index=False)
    print(f"  medications.csv: {medications.shape}")

    print("Decomposition complete.")


if __name__ == "__main__":
    run()
