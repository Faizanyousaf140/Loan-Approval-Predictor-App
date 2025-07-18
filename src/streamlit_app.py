import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🏦 Loan Approval Prediction App")
st.markdown("Enter applicant information to check whether the loan will be approved.")

# Load the saved model
@st.cache_resource
def load_model():
    try:
        path = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pkl')
        model_package = joblib.load(path)
        return model_package
    except FileNotFoundError:
        st.error("Model not found! Please run the training notebooks first.")
        return None

# Preprocessing function
def preprocess_input(data, label_encoders, scaler, use_scaling):
    processed_data = data.copy()
    
    # Create new features
    processed_data['Total_Income'] = processed_data['ApplicantIncome'] + processed_data['CoapplicantIncome']
    processed_data['Income_to_Loan_Ratio'] = processed_data['Total_Income'] / (processed_data['LoanAmount'] + 1)
    
    # Encode categorical features
    categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
    
    for feature in categorical_features:
        if feature in processed_data.columns and feature in label_encoders:
            try:
                processed_data[feature] = label_encoders[feature].transform([processed_data[feature]])[0]
            except ValueError:
                processed_data[feature] = 0  # Unknown category handling

    # Apply scaling if required
    if use_scaling and scaler:
        num_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History', 'Total_Income', 'Income_to_Loan_Ratio']
        processed_data[num_features] = scaler.transform(processed_data[num_features])

    return processed_data

# Load model
model_package = load_model()

if model_package:
    model = model_package['model']
    label_encoders = model_package['label_encoders']
    scaler = model_package['scaler']
    use_scaling = model_package.get('use_scaling', False)

    # Input form
    with st.form("loan_form"):
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["Yes", "No"])
        applicant_income = st.number_input("Applicant Income", min_value=0)
        coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
        loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0)
        loan_term = st.number_input("Loan Term (in days)", min_value=1, value=360)
        credit_history = st.selectbox("Credit History", [1.0, 0.0])
        property_area = st.selectbox("Property Area", ["Urban", "Rural", "Semiurban"])
        
        submitted = st.form_submit_button("Predict")

    if submitted:
        input_data = pd.DataFrame([{
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history,
            "Property_Area": property_area
        }])

        # Preprocess and predict
        processed = preprocess_input(input_data, label_encoders, scaler, use_scaling)
        prediction = model.predict(processed)[0]

        # Show result
        if prediction == 1:
            st.success("✅ Loan will be approved!")
        else:
            st.error("❌ Loan will not be approved.")
