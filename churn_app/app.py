import streamlit as st
import pandas as pd
import joblib

model = joblib.load("best_model.joblib")
scaler = joblib.load("scaler.joblib")
all_cols = joblib.load("all_columns.joblib")
sel_cols = joblib.load("selected_cols.joblib")

st.title("Customer Churn Prediction")
st.write("Enter customer details to predict churn.")

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
with col2:
    protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
    total = st.number_input("Total Charges", 0.0, 10000.0, 800.0)

if st.button("Predict"):
    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": lines, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }])

    # Same feature engineering as training
    row["AvgMonthlySpend"] = row["TotalCharges"] / (row["tenure"] + 1)
    row["TenureGroup"] = pd.cut(row["tenure"], bins=[-1, 12, 24, 48, 72],
                                labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
    services = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]
    row["NumServices"] = (row[services] == "Yes").sum(axis=1)
    row["HasFamily"] = ((row["Partner"] == "Yes") | (row["Dependents"] == "Yes")).astype(int)

    # Encode, align columns, select, scale
    enc = pd.get_dummies(row).reindex(columns=all_cols, fill_value=0)
    X_in = scaler.transform(enc[sel_cols])

    prob = model.predict_proba(X_in)[0][1]
    if prob >= 0.5:
        st.error(f"Likely to CHURN (probability: {prob:.2%})")
    else:
        st.success(f"Likely to STAY (probability: {prob:.2%})")
