"""
Build a featuretools EntitySet from the 4 processed CSV tables.
"""

import pathlib
import pandas as pd
import featuretools as ft

DATA_DIR = pathlib.Path(__file__).parents[2] / "data" / "processed"


def build_entityset(data_dir: pathlib.Path = DATA_DIR) -> ft.EntitySet:
    patients    = pd.read_csv(data_dir / "patients.csv")
    admissions  = pd.read_csv(data_dir / "admissions.csv")
    diagnoses   = pd.read_csv(data_dir / "diagnoses.csv")
    medications = pd.read_csv(data_dir / "medications.csv")

    # Drop the target column — must never enter the EntitySet
    admissions = admissions.drop(columns=["readmitted_30d"], errors="ignore")

    es = ft.EntitySet(id="readmission")

    es.add_dataframe(
        dataframe_name="patients",
        dataframe=patients,
        index="patient_nbr",
    )
    es.add_dataframe(
        dataframe_name="admissions",
        dataframe=admissions,
        index="admission_id",
    )
    es.add_dataframe(
        dataframe_name="diagnoses",
        dataframe=diagnoses,
        index="diagnosis_id",
    )
    es.add_dataframe(
        dataframe_name="medications",
        dataframe=medications,
        index="medication_id",
    )

    # Relationships
    es.add_relationship("patients",   "patient_nbr",  "admissions",  "patient_nbr")
    es.add_relationship("admissions", "admission_id", "diagnoses",   "admission_id")
    es.add_relationship("admissions", "admission_id", "medications", "admission_id")

    return es


def build_entityset_from_dicts(
    patients_dict: list[dict],
    admissions_dict: list[dict],
    diagnoses_dict: list[dict],
    medications_dict: list[dict],
) -> ft.EntitySet:
    """Build a single-admission EntitySet for inference."""
    return build_entityset_from_dataframes(
        patients    = pd.DataFrame(patients_dict),
        admissions  = pd.DataFrame(admissions_dict),
        diagnoses   = pd.DataFrame(diagnoses_dict),
        medications = pd.DataFrame(medications_dict),
    )


def build_entityset_from_dataframes(
    patients: pd.DataFrame,
    admissions: pd.DataFrame,
    diagnoses: pd.DataFrame,
    medications: pd.DataFrame,
) -> ft.EntitySet:
    admissions = admissions.drop(columns=["readmitted_30d"], errors="ignore")

    es = ft.EntitySet(id="readmission_infer")
    es.add_dataframe(dataframe_name="patients",    dataframe=patients,    index="patient_nbr")
    es.add_dataframe(dataframe_name="admissions",  dataframe=admissions,  index="admission_id")
    es.add_dataframe(dataframe_name="diagnoses",   dataframe=diagnoses,   index="diagnosis_id")
    es.add_dataframe(dataframe_name="medications", dataframe=medications, index="medication_id")

    es.add_relationship("patients",   "patient_nbr",  "admissions",  "patient_nbr")
    es.add_relationship("admissions", "admission_id", "diagnoses",   "admission_id")
    es.add_relationship("admissions", "admission_id", "medications", "admission_id")

    return es
