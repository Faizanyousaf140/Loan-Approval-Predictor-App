#!/usr/bin/env python3
"""
Loan Approval Prediction - Command Line Interface
Simple CLI tool for loan approval prediction
"""

import pandas as pd
import numpy as np
import joblib
import argparse
import sys
import os

def load_model(model_path='models/best_model.pkl'):
    """Load the trained model"""
    try:
        model_package = joblib.load(model_path)
        return model_package
    except FileNotFoundError:
        print("❌ Error: Model not found!")
        print("Please run the training notebooks first to create the model.")
        sys.exit(1)

def preprocess_input(data, label_encoders, scaler, use_scaling):
    """Preprocess user input data"""
    processed_data = data.copy()
    
    # Create new features
    processed_data['Total_Income'] = processed_data['ApplicantIncome'] + processed_data['CoapplicantIncome']
    processed_data['Income_to_Loan_Ratio'] = processed_data['Total_Income'] / (processed_data['LoanAmount'] + 1)
    
    # Encode categorical variables
    categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
    
    for feature in categorical_features:
        if feature in processed_data.columns and feature in label_encoders:
            try:
                processed_data[feature] = label_encoders[feature].transform(processed_data[feature])
            except ValueError:
                processed_data[feature] = 0
    
    # Scale numerical features if needed
    if use_scaling:
        numerical_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Total_Income', 'Income_to_Loan_Ratio']
        processed_data[numerical_features] = scaler.transform(processed_data[numerical_features])
    
    return processed_data

def get_user_input():
    """Get loan details from user input"""
    print("🏦 Loan Approval Prediction System")
    print("=" * 40)
    print("Please enter the following details:")
    
    # Personal Information
    print("\n📋 Personal Information:")
    gender = input("Gender (Male/Female): ").strip()
    married = input("Married (Yes/No): ").strip()
    dependents = input("Number of Dependents (0/1/2/3+): ").strip()
    education = input("Education (Graduate/Not Graduate): ").strip()
    self_employed = input("Self Employed (Yes/No): ").strip()
    
    # Financial Information
    print("\n💰 Financial Information:")
    try:
        applicant_income = float(input("Applicant Income: "))
        coapplicant_income = float(input("Coapplicant Income (0 if none): "))
        loan_amount = float(input("Loan Amount: "))
        loan_term = float(input("Loan Term in days (360/180/240/300/480): "))
        credit_history = int(input("Credit History (1 for Good, 0 for Poor): "))
    except ValueError:
        print("❌ Error: Please enter valid numeric values for financial information.")
        sys.exit(1)
    
    property_area = input("Property Area (Urban/Semiurban/Rural): ").strip()
    
    # Create input dataframe
    input_data = pd.DataFrame({
        'Gender': [gender],
        'Married': [married],
        'Dependents': [dependents],
        'Education': [education],
        'Self_Employed': [self_employed],
        'ApplicantIncome': [applicant_income],
        'CoapplicantIncome': [coapplicant_income],
        'LoanAmount': [loan_amount],
        'Loan_Amount_Term': [loan_term],
        'Credit_History': [credit_history],
        'Property_Area': [property_area]
    })
    
    return input_data

def predict_single():
    """Predict loan approval for single applicant"""
    # Load model
    model_package = load_model()
    
    # Extract components
    model = model_package['model']
    label_encoders = model_package['label_encoders']
    target_encoder = model_package['target_encoder']
    scaler = model_package['scaler']
    use_scaling = model_package['use_scaling']
    feature_columns = model_package['feature_columns']
    model_name = model_package['model_name']
    accuracy = model_package['accuracy']
    
    print(f"\n🤖 Using {model_name} model (Accuracy: {accuracy:.2%})")
    
    # Get user input
    input_data = get_user_input()
    
    try:
        # Preprocess the input
        processed_input = preprocess_input(input_data, label_encoders, scaler, use_scaling)
        
        # Convert to dataframe and reorder columns
        input_df = processed_input.reindex(columns=feature_columns, fill_value=0)
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        prediction_proba = model.predict_proba(input_df)[0]
        
        # Decode prediction
        prediction_label = target_encoder.inverse_transform([prediction])[0]
        
        # Display results
        print("\n" + "=" * 40)
        print("🎯 PREDICTION RESULT")
        print("=" * 40)
        
        if prediction_label == 'Y':
            print("✅ Status: LOAN APPROVED")
        else:
            print("❌ Status: LOAN REJECTED")
        
        # Show probability
        approval_prob = prediction_proba[1] if target_encoder.classes_[1] == 'Y' else prediction_proba[0]
        print(f"📊 Approval Probability: {approval_prob:.2%}")
        
        # Show confidence bar
        bar_length = 20
        filled_length = int(bar_length * approval_prob)
        bar = '█' * filled_length + '░' * (bar_length - filled_length)
        print(f"📈 Confidence: |{bar}| {approval_prob:.1%}")
        
        print("\n" + "=" * 40)
        
    except Exception as e:
        print(f"❌ Error during prediction: {str(e)}")
        sys.exit(1)

def predict_batch(file_path):
    """Predict loan approval for batch of applicants"""
    if not os.path.exists(file_path):
        print(f"❌ Error: File '{file_path}' not found!")
        sys.exit(1)
    
    # Load model
    model_package = load_model()
    
    # Extract components
    model = model_package['model']
    label_encoders = model_package['label_encoders']
    target_encoder = model_package['target_encoder']
    scaler = model_package['scaler']
    use_scaling = model_package['use_scaling']
    feature_columns = model_package['feature_columns']
    model_name = model_package['model_name']
    accuracy = model_package['accuracy']
    
    print(f"🤖 Using {model_name} model (Accuracy: {accuracy:.2%})")
    
    try:
        # Load data
        data = pd.read_csv(file_path)
        print(f"📁 Loaded {len(data)} records from {file_path}")
        
        # Process each row
        results = []
        for idx, row in data.iterrows():
            try:
                # Preprocess
                processed_input = preprocess_input(row, label_encoders, scaler, use_scaling)
                input_df = pd.DataFrame([processed_input])
                input_df = input_df.reindex(columns=feature_columns, fill_value=0)
                
                # Predict
                prediction = model.predict(input_df)[0]
                prediction_proba = model.predict_proba(input_df)[0]
                prediction_label = target_encoder.inverse_transform([prediction])[0]
                
                approval_prob = prediction_proba[1] if target_encoder.classes_[1] == 'Y' else prediction_proba[0]
                
                results.append({
                    'Loan_ID': row.get('Loan_ID', f'LOAN_{idx+1}'),
                    'Prediction': prediction_label,
                    'Approval_Probability': approval_prob
                })
                
            except Exception as e:
                print(f"⚠️ Warning: Error processing row {idx+1}: {str(e)}")
                results.append({
                    'Loan_ID': row.get('Loan_ID', f'LOAN_{idx+1}'),
                    'Prediction': 'ERROR',
                    'Approval_Probability': 0.0
                })
        
        # Create results dataframe
        results_df = pd.DataFrame(results)
        
        # Save results
        output_file = file_path.replace('.csv', '_predictions.csv')
        results_df.to_csv(output_file, index=False)
        
        print(f"\n✅ Batch prediction completed!")
        print(f"📊 Results saved to: {output_file}")
        
        # Show summary
        approved = len(results_df[results_df['Prediction'] == 'Y'])
        rejected = len(results_df[results_df['Prediction'] == 'N'])
        errors = len(results_df[results_df['Prediction'] == 'ERROR'])
        
        print(f"\n📈 Summary:")
        print(f"   Approved: {approved}")
        print(f"   Rejected: {rejected}")
        print(f"   Errors: {errors}")
        print(f"   Total: {len(results_df)}")
        
        if approved > 0:
            avg_prob = results_df[results_df['Prediction'] == 'Y']['Approval_Probability'].mean()
            print(f"   Average approval probability: {avg_prob:.2%}")
        
    except Exception as e:
        print(f"❌ Error during batch prediction: {str(e)}")
        sys.exit(1)

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Loan Approval Prediction CLI')
    parser.add_argument('--file', '-f', type=str, help='CSV file for batch prediction')
    parser.add_argument('--model', '-m', type=str, default='models/best_model.pkl', 
                       help='Path to model file')
    
    args = parser.parse_args()
    
    if args.file:
        predict_batch(args.file)
    else:
        predict_single()

if __name__ == "__main__":
    main()