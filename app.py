import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load the trained model
model = joblib.load("churn_model.pkl")

st.title("📊 Customer Churn Prediction App")
st.write("Upload customer data and predict churn easily!")

# Upload CSV
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.write("### Uploaded Data Preview")
    st.dataframe(data.head())

    # Drop unnecessary column if exists
    if "customerID" in data.columns:
        data.drop("customerID", axis=1, inplace=True)

    # Convert categorical to numeric
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors='coerce')
    data.dropna(inplace=True)
    data = pd.get_dummies(data, drop_first=True)

    # Align columns with model
    model_data = pd.read_csv("data.csv")
    model_data.drop("customerID", axis=1, inplace=True)
    model_data["TotalCharges"] = pd.to_numeric(model_data["TotalCharges"], errors='coerce')
    model_data.dropna(inplace=True)
    model_data = pd.get_dummies(model_data, drop_first=True)

    # Match columns
    for col in model_data.drop("Churn_Yes", axis=1).columns:
        if col not in data.columns:
            data[col] = 0

    data = data[model_data.drop("Churn_Yes", axis=1).columns]

    # Predict
    predictions = model.predict(data)
    st.write("### Predictions")
    data["Predicted Churn"] = ["Yes" if p == 1 else "No" for p in predictions]
    st.dataframe(data)

    # Visualization
    st.write("### Churn Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x="Predicted Churn", data=data, palette="coolwarm", ax=ax)
    st.pyplot(fig)
