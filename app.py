import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Heart Attack Prediction AI Agent",
    page_icon="❤️",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("heart_attack_model.pkl")
scaler = joblib.load("scaler.pkl")

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("❤️ AI Healthcare Assistant")

page = st.sidebar.selectbox(
    "Select Page",
    ["Home", "Prediction"]
)

# ==========================
# HOME PAGE
# ==========================

if page == "Home":

    st.title("❤️ Heart Attack Prediction AI Agent")

    st.markdown("""
### Welcome

This AI Agent predicts heart attack risk using Machine Learning.

### Features

- Heart Attack Prediction
- Risk Probability
- Emergency Alert
- Precautions
- Diet Plan
- Medicine Information
- PDF Report
""")

# ==========================
# PREDICTION PAGE
# ==========================

if page == "Prediction":

    st.title("🩺 Patient Details")

    col1, col2 = st.columns(2)

    with col1:

        patient_name = st.text_input("Patient Name")

        patient_id = st.text_input("Patient ID")

        age = st.number_input("Age",20,100,45)

        gender = st.selectbox(
            "Gender",
            ["Male","Female"]
        )

        phone = st.text_input("Phone Number")

        cp = st.selectbox(
            "Chest Pain Type",
            [0,1,2,3]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure",
            80,
            250,
            120
        )

    with col2:

        chol = st.number_input(
            "Cholesterol",
            100,
            600,
            220
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar",
            [0,1]
        )

        restecg = st.selectbox(
            "Rest ECG",
            [0,1,2]
        )

        thalach = st.number_input(
            "Maximum Heart Rate",
            60,
            220,
            150
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            [0,1]
        )

        oldpeak = st.number_input(
            "Old Peak",
            0.0,
            10.0,
            1.0
        )

        slope = st.selectbox(
            "Slope",
            [0,1,2]
        )

        ca = st.selectbox(
            "Major Vessels",
            [0,1,2,3,4]
        )

        thal = st.selectbox(
            "Thal",
            [0,1,2,3]
        )

    if st.button("❤️ Predict Heart Attack Risk"):

        patient = np.array([[
            age,
            1 if gender=="Male" else 0,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal
        ]])

        patient = scaler.transform(patient)

        prediction = model.predict(patient)[0]

        probability = model.predict_proba(patient)[0][1] * 100

        risk = "HIGH RISK" if prediction == 1 else "LOW RISK"

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("🔴 HIGH RISK")
        else:
            st.success("🟢 LOW RISK")

        st.metric(
            "Risk Probability",
            f"{probability:.2f}%"
        )
        st.metric(
    "Risk Probability",
    f"{probability:.2f}%"
)
                # ==========================
        # Emergency Alert
        # ==========================

        if prediction == 1:

            st.error("🚨 EMERGENCY ALERT")

            st.warning("""
Please consult a Cardiologist immediately.

• Visit the nearest hospital

• Monitor Blood Pressure

• Avoid heavy exercise

• Do not ignore chest pain
""")

        else:

            st.success("Patient is currently at Low Risk.")

        # ==========================
        # Precautions
        # ==========================

        st.subheader("🛡 Precautions")

        precautions = pd.DataFrame({

            "Precautions":[

                "Stop Smoking",

                "Avoid Alcohol",

                "Reduce Salt Intake",

                "Exercise Daily",

                "Maintain Healthy Weight",

                "Reduce Stress",

                "Sleep 7-8 Hours",

                "Regular Health Checkup"

            ]

        })

        st.table(precautions)

        # ==========================
        # Diet Plan
        # ==========================

        st.subheader("🥗 Diet Plan")

        diet = pd.DataFrame({

            "Meal":[

                "Breakfast",

                "Lunch",

                "Evening Snack",

                "Dinner"

            ],

            "Recommended Food":[

                "Oats + Fruits + Low-fat Milk",

                "Brown Rice + Dal + Salad",

                "Green Tea + Dry Fruits",

                "Chapati + Vegetable Curry + Soup"

            ]

        })

        st.table(diet)

        # ==========================
        # Medicine Information
        # ==========================

        st.subheader("💊 Medicine Information")

        medicine = pd.DataFrame({

            "Medicine":[

                "Aspirin",

                "Atorvastatin",

                "Clopidogrel",

                "Metoprolol"

            ],

            "Purpose":[

                "Blood Thinner",

                "Lower Cholesterol",

                "Prevent Blood Clots",

                "Control Blood Pressure"

            ]

        })

        st.table(medicine)

        st.info(
            "⚠ Educational information only. Never take medicines without consulting a qualified doctor."
        )

        # ==========================
        # Save Patient History
        # ==========================

        import os

        history = pd.DataFrame({

            "Patient ID":[patient_id],

            "Patient Name":[patient_name],

            "Age":[age],

            "Gender":[gender],

            "Phone":[phone],

            "Risk":[risk],

            "Probability":[round(probability,2)]

        })

        if os.path.exists("patient_history.csv"):

            history.to_csv(

                "patient_history.csv",

                mode="a",

                header=False,

                index=False

            )

        else:

            history.to_csv(

                "patient_history.csv",

                index=False

            )

        st.success("✅ Patient History Saved Successfully")

        # ==========================
        # Display Patient History
        # ==========================

        st.subheader("📋 Patient History")

        history_df = pd.read_csv("patient_history.csv")

        st.dataframe(history_df)

        # ==========================
        # PDF Report Notice
        # ==========================

        st.subheader("📄 Patient Report")

        st.success("""
The patient report is ready.

In the next step, we will generate a downloadable PDF report containing:

• Patient Details

• Prediction Result

• Risk Probability

• Precautions

• Diet Plan

• Medicine Information

• Date & Time
""")