"""Page 1 — Patient form → readmission risk prediction."""

import os
import requests
import streamlit as st
import plotly.graph_objects as go

API = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")

st.title("Patient Admission Risk Assessment")

# ── Input form ────────────────────────────────────────────────────────────────
with st.form("admission_form"):
    st.subheader("Demographics")
    c1, c2, c3 = st.columns(3)
    race   = c1.selectbox("Race", ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Unknown"])
    gender = c2.selectbox("Gender", ["Male", "Female", "Unknown/Invalid"])
    age    = c3.selectbox("Age Bracket", [f"[{i}-{i+10})" for i in range(0, 100, 10)])

    st.subheader("Admission Details")
    c4, c5, c6 = st.columns(3)
    admission_type      = c4.selectbox("Admission Type", [1, 2, 3, 4, 5, 6, 7, 8],
                                        format_func=lambda x: {1:"Emergency",2:"Urgent",3:"Elective",
                                                                 4:"Newborn",5:"Not Available",
                                                                 6:"NULL",7:"Trauma Center",8:"Not Mapped"}.get(x,str(x)))
    discharge_disp      = c5.number_input("Discharge Disposition ID", 1, 28, 1)
    admission_source    = c6.selectbox("Admission Source", [1, 7, 17],
                                        format_func=lambda x: {1:"Physician Referral",7:"Emergency Room",17:"NULL"}.get(x,str(x)))
    time_in_hospital    = st.slider("Time in Hospital (days)", 1, 14, 3)
    medical_specialty   = st.text_input("Medical Specialty", "InternalMedicine")

    st.subheader("Clinical Metrics")
    c7, c8, c9 = st.columns(3)
    num_lab   = c7.number_input("Lab Procedures", 0, 132, 40)
    num_proc  = c8.number_input("Procedures", 0, 6, 1)
    num_meds  = c9.number_input("Medications", 0, 81, 15)

    c10, c11, c12 = st.columns(3)
    n_out  = c10.number_input("Prior Outpatient", 0, 42, 0)
    n_er   = c11.number_input("Prior Emergency",  0, 76, 0)
    n_in   = c12.number_input("Prior Inpatient",  0, 21, 0)

    n_diag     = st.slider("Number of Diagnoses", 1, 16, 9)
    glu        = st.selectbox("Max Glucose Serum", ["None", "Norm", ">200", ">300"])
    a1c        = st.selectbox("HbA1c Result", ["None", "Norm", ">7", ">8"])
    change     = st.radio("Diabetes Med Change", ["Ch", "No"], horizontal=True)
    diab_med   = st.radio("On Diabetes Medication", ["Yes", "No"], horizontal=True)

    st.subheader("Diagnoses (ICD-9)")
    diag1 = st.text_input("Primary Diagnosis", "250.01")
    diag2 = st.text_input("Secondary Diagnosis", "401.9")

    st.subheader("Active Medications")
    drug_options = ["insulin", "metformin", "glipizide", "glyburide", "pioglitazone",
                    "rosiglitazone", "repaglinide", "nateglinide"]
    selected_drugs = st.multiselect("Select medications (all assumed Steady)", drug_options, default=["insulin"])

    submitted = st.form_submit_button("Predict Readmission Risk", use_container_width=True)

# ── Call API and display result ───────────────────────────────────────────────
if submitted:
    payload = {
        "race": race, "gender": gender, "age": age,
        "admission_type_id": admission_type,
        "discharge_disposition_id": int(discharge_disp),
        "admission_source_id": admission_source,
        "time_in_hospital": time_in_hospital,
        "medical_specialty": medical_specialty,
        "num_lab_procedures": int(num_lab),
        "num_procedures": int(num_proc),
        "num_medications": int(num_meds),
        "number_outpatient": int(n_out),
        "number_emergency": int(n_er),
        "number_inpatient": int(n_in),
        "number_diagnoses": int(n_diag),
        "max_glu_serum": glu,
        "A1Cresult": a1c,
        "change": change,
        "diabetesMed": diab_med,
        "diagnoses": [
            {"icd9_code": diag1, "rank": 1},
            {"icd9_code": diag2, "rank": 2},
        ] if diag1 else [],
        "medications": [{"drug_name": d, "dosage_change": "Steady"} for d in selected_drugs],
    }

    with st.spinner("Computing risk..."):
        try:
            resp = requests.post(f"{API}/predict", json=payload, timeout=60)
            resp.raise_for_status()
            result = resp.json()
            st.session_state["last_request"]    = payload
            st.session_state["last_prediction"] = result
        except Exception as e:
            st.error(f"API error: {e}")
            st.stop()

    prob  = result["readmission_probability"]
    tier  = result["risk_tier"]
    color = {"Low": "green", "Medium": "orange", "High": "red"}[tier]

    st.divider()
    st.subheader("Result")
    col_a, col_b = st.columns([1, 2])

    with col_a:
        st.metric("30-day Readmission Risk", f"{prob:.1%}")
        if tier == "High":
            st.error(f"Risk Tier: {tier}")
        elif tier == "Medium":
            st.warning(f"Risk Tier: {tier}")
        else:
            st.success(f"Risk Tier: {tier}")

    with col_b:
        factors = result["top_risk_factors"]
        fig = go.Figure(go.Bar(
            x=[f["shap_value"] for f in factors],
            y=[f["feature"] for f in factors],
            orientation="h",
            marker_color=["crimson" if v > 0 else "steelblue" for v in [f["shap_value"] for f in factors]],
        ))
        fig.update_layout(
            title="Top 5 Risk Factors (SHAP)",
            xaxis_title="SHAP value",
            height=300,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.caption("Navigate to **Local Explanation** in the sidebar for full SHAP + LIME analysis.")
