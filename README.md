# 🏦 Loan Approval Prediction System

A complete end-to-end machine learning project for predicting loan approval status. This system includes data preprocessing, model training, evaluation, and user-friendly prediction interfaces.

## 📁 Project Structure

```
loan_approval_project/
├── data/
│   ├── train_u6lujuX_CVtuZ9i.csv    # Training data
│   └── test_Y3wMUE5_7gLdaTN.csv     # Test data
├── models/
│   └── best_model.pkl               # Saved trained model
├── notebooks/
│   ├── 1_data_exploration.ipynb     # Data exploration
│   ├── 2_model_training.ipynb       # Model training & evaluation
│   └── 3_model_comparison.ipynb     # Compare multiple models
├── src/
│   ├── streamlit_app.py             # Streamlit web interface
│   └── cli_predictor.py             # Command line interface
├── requirements.txt                 # Dependencies
└── README.md                        # This file
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create project directory
mkdir loan_approval_project
cd loan_approval_project

# Create subdirectories
mkdir data models notebooks src

# Install dependencies
pip install -r requirements.txt
```

### 2. Add Your Data

Place your CSV files in the `data/` folder:
- `train_u6lujuX_CVtuZ9i.csv` - Training data with target variable
- `test_Y3wMUE5_7gLdaTN.csv` - Test data for predictions

### 3. Run the Notebooks

Execute the notebooks in order:

```bash
# 1. Data Exploration
jupyter notebook notebooks/1_data_exploration.ipynb

# 2. Model Training
jupyter notebook notebooks/2_model_training.ipynb

# 3. Model Comparison (Optional)
jupyter notebook notebooks/3_model_comparison.ipynb
```

### 4. Use the Prediction Interface

#### Option A: Streamlit Web Interface
```bash
cd src
streamlit run streamlit_app.py
```

#### Option B: Command Line Interface
```bash
# Single prediction
python src/cli_predictor.py

# Batch prediction
python src/cli_predictor.py --file data/test_Y3wMUE5_7gLdaTN.csv
```

## 📊 Features

### Data Processing
- ✅ Automatic missing value handling
- ✅ Categorical variable encoding
- ✅ Feature engineering (Total Income, Income-to-Loan Ratio)
- ✅ Data scaling for relevant models

### Model Training
- ✅ Multiple algorithms (Random Forest, Logistic Regression, Gradient Boosting, SVM)
- ✅ Cross-validation for robust evaluation
- ✅ Hyperparameter tuning with GridSearchCV
- ✅ Model comparison and selection

### Prediction Interfaces
- ✅ Interactive web interface with Streamlit
- ✅ Command line interface for batch processing
- ✅ Real-time prediction with confidence scores
- ✅ Input validation and error handling

## 🔧 Usage Examples

### Single Prediction (CLI)
```bash
python src/cli_predictor.py
```
Follow the prompts to enter loan details and get instant predictions.

### Batch Prediction (CLI)
```bash
python src/cli_predictor.py --file data/test_Y3wMUE5_7gLdaTN.csv
```
Processes multiple loan applications from a CSV file.

### Web Interface
```bash
streamlit run src/streamlit_app.py
```
Opens a user-friendly web interface for loan prediction.

## 📈 Model Performance

The system automatically selects the best performing model based on:
- Validation accuracy
- Cross-validation scores
- Hyperparameter optimization

Typical performance metrics:
- **Accuracy**: 80-85%
- **Precision**: 75-90%
- **Recall**: 70-85%

## 🎯 Key Learning Objectives

✅ **End-to-end ML Pipeline**: Complete workflow from data to deployment
✅ **Data Preprocessing**: Handling real-world messy data
✅ **Model Selection**: Comparing multiple algorithms
✅ **Hyperparameter Tuning**: Optimizing model performance
✅ **Model Persistence**: Saving and loading trained models
✅ **User Interfaces**: Creating practical prediction tools
✅ **Error Handling**: Robust production-ready code

## 📝 Input Features

The model uses the following features for prediction:

**Personal Information:**
- Gender (Male/Female)
- Married (Yes/No)
- Dependents (0/1/2/3+)
- Education (Graduate/Not Graduate)
- Self Employed (Yes/No)

**Financial Information:**
- Applicant Income
- Coapplicant Income
- Loan Amount
- Loan Amount Term
- Credit History (1=Good, 0=Poor)
- Property Area (Urban/Semiurban/Rural)

## 🔍 Output

The system provides:
- **Prediction**: Approved (Y) or Rejected (N)
- **Confidence Score**: Probability of approval (0-100%)
- **Model Information**: Which model was used and its accuracy

## 🛠️ Customization

### Adding New Models
Add new models in `notebooks/3_model_comparison.ipynb`:
```python
models = {
    'Random Forest': RandomForestClassifier(random_state=42),
    'Your New Model': YourNewModelClassifier(random_state=42),
    # ... other models
}
```

### Feature Engineering
Add new features in the preprocessing function:
```python
def preprocess_data(df):
    # ... existing code ...
    
    # Add your new features
    data['Your_New_Feature'] = data['Feature1'] * data['Feature2']
    
    return data
```

## Medium Blog Link
https://medium.com/@faizanyousaf140/from-data-to-decisions-building-a-loan-approval-predictor-with-machine-learning-streamlit-dcc9f1d0d4a6

## 📚 Next Steps

1. **Deploy to Cloud**: Use services like Heroku, AWS, or GCP
2. **Add More Models**: Try ensemble methods or deep learning
3. **Feature Engineering**: Create more sophisticated features
4. **A/B Testing**: Test different model versions
5. **Monitor Performance**: Track model performance over time

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements!

## 📄 License

This project is for educational purposes. Use responsibly!

---

**Happy Predicting! 🎉**
