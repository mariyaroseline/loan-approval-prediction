# Loan Approval Prediction System

An end-to-end machine learning project that predicts loan approval status based on applicant financial and personal details.  
This project covers the complete pipeline, including data preprocessing, feature engineering, model training, evaluation, and deployment through an interactive Streamlit dashboard.

## Overview

Financial institutions evaluate multiple factors before approving loans.  
This project develops a Logistic Regression model to assist in automating and supporting loan approval decisions using structured data.

## Objectives

- Analyze applicant data to identify key factors influencing loan approval  
- Build a reliable classification model  
- Evaluate model performance using standard metrics  
- Provide an interactive interface for real-time predictions  

## Features

- Data cleaning and preprocessing  
- Feature engineering (total_assets)  
- Exploratory Data Analysis (EDA)  
- Logistic Regression model  
- Model evaluation (accuracy, precision, recall, F1-score)  
- Feature importance interpretation  
- Streamlit-based user interface  
- MySQL integration for data storage  


## Model Performance

| Metric     | Value  |
|------------|--------|
| Accuracy   | ~91%   |
| Precision  | ~0.91  |
| Recall     | ~0.90  |
| F1 Score   | ~0.90  |

The model demonstrates balanced and consistent performance across evaluation metrics.

## Key Insights

- CIBIL score is the most influential factor in loan approval  
- Higher loan amounts slightly increase the probability of rejection  
- Higher income and total assets improve approval likelihood  
- Financial stability is a primary driver of loan approval decisions  

## Dashboard

The project includes a Streamlit dashboard that enables:

- Input of applicant details  
- Real-time prediction of loan approval  
- Display of prediction confidence  
- Visualization of key data insights  

## Project Structure

loan-approval-prediction/

data/  
  raw/  
  processed/  

models/  
  loan_model.pkl  

outputs/  
  plots/  

src/  
  data_preprocessing.py  
  train_model.py  
  evaluate_model.py  
  database.py  
  eda.py  

app.py  
main.py  
requirements.txt  
README.md  

## Setup Instructions

### Clone the repository
git clone <your-repo-link>  
cd loan-approval-prediction  

### Install dependencies
pip install -r requirements.txt  

### Run the pipeline
python main.py  

### Launch the dashboard
streamlit run app.py  

## Technologies Used

- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Matplotlib  
- Seaborn  
- Streamlit  
- MySQL  

## Future Enhancements

- Deploy the application to a cloud platform  
- Add multiple machine learning models for comparison  
- Improve user interface with advanced components  
- Implement authentication and user management  

## Conclusion

This project demonstrates a complete machine learning workflow from data preprocessing to deployment.  
It highlights how predictive modeling can support decision-making in financial systems.

## Author
Mariya Roseline A