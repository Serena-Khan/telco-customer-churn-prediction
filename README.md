# Telco Customer Churn Prediction Project

## Project Objective

The goal of this project is to predict customer churn for a telecommunications company. Churn prediction helps the company identify customers who are likely to leave, enabling proactive retention strategies and improving customer satisfaction.

**Target Audience:** Company executives, data teams, and stakeholders interested in actionable insights for customer retention.

---

---

## Running the Application

To run the Streamlit application locally:

1. **Install Dependencies:**
   Ensure you have Python installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the App:**
   ```bash
   streamlit run app.py
   ```

The application will open in your default web browser.

---

## Dataset Description

- **Source:** Kaggle – Telco Customer Churn Dataset
- **Size:** 7,043 customers, 21 features
- **Columns Overview:**
  - `customerID`: Unique customer identifier
  - `gender`, `SeniorCitizen`, `Partner`, `Dependents`
  - `tenure`, `PhoneService`, `MultipleLines`, `InternetService`
  - `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`
  - `StreamingTV`, `StreamingMovies`
  - `Contract`, `PaperlessBilling`, `PaymentMethod`
  - `MonthlyCharges`, `TotalCharges`
  - `Churn`: Target variable (Yes/No)

**Data Notes:**
- Missing values in `TotalCharges` were handled.
- Categorical columns were cleaned and encoded.
- Numerical features were scaled for modeling.

---

## Key Findings / Insights from the Model

We trained **Random Forest** and **Logistic Regression** models. Random Forest provided better predictive performance and captured non-linear patterns in the data.

**Top Predictors of Churn:**
1. **TotalCharges:** Customers with lower total charges (shorter tenure) are more likely to churn.
2. **MonthlyCharges:** Higher monthly charges correlate with churn.
3. **Tenure:** Shorter tenure increases churn likelihood.
4. **Contract Type:** Month-to-month contracts significantly increase churn risk.
5. **Payment Method (Electronic Check):** Customers paying via electronic check churn more often.
6. **Internet Service (Fiber Optic):** Fiber optic users churn more due to cost/service issues.
7. **TechSupport / OnlineSecurity:** Lack of support services increases churn probability.

**Visual Insights:**

![Churn Distribution](./plots/churn_distribution.png)  
*Figure 1: Distribution of churned vs. retained customers*

![Feature Importance](./plots/feature_importance.png)  
*Figure 2: Random Forest feature importance*

![Confusion Matrix](./plots/confusion_matrix_rf.png)  
*Figure 3: Model performance on test data*

---

## Interpretation of Results

- Customers with **short tenure and low total charges** may be new or dissatisfied, making them prone to churn.
- **Month-to-month contracts** provide flexibility, but increase churn risk.
- **High monthly charges** without additional value-added services lead to dissatisfaction.
- **Electronic check payment** may indicate less automated or stable billing, contributing to churn.
- Absence of **support services** reduces perceived value, affecting retention.

---

## Limitations

- Dataset is limited to **7,043 customers** from one company; may not generalize to all telecom companies.
- Only a subset of customer attributes is considered; external factors like competitor offers or regional issues are not included.
- Random Forest is **less interpretable** than linear models; understanding exact decision pathways can be challenging.
- Batch predictions and large-scale deployment require integration with company databases.

---

## Next Steps / Recommendations

1. Implement **batch prediction pipeline** for all customers.
2. Integrate predictions with **real-time dashboards** for customer support and marketing teams.
3. Collect and incorporate **additional features** (customer complaints, call logs, region, usage patterns) to improve model accuracy.
4. Test **other machine learning models** like XGBoost or Gradient Boosting for potentially higher performance.
5. Deploy as a **web or desktop application** for internal use by executives and retention teams.

---

## Project Artifacts

- **Streamlit App:**
  - `app.py`: Main application for single and batch predictions.
- **Source Code (`src/`):**
  - `src/preprocessing.py`: Data preprocessing logic.
  - `src/inference.py`: Model loading and prediction logic.
- **Notebooks:**
  - `notebooks/churn_project.ipynb`: Complete data preprocessing, EDA, modeling, and evaluation.
- **Models:**
  - `models/rf_model.pkl`: Trained Random Forest model.
  - `models/scaler.pkl`: Feature scaler used during training.
  - `models/X_columns.pkl`: Feature column names for model input.
- **Data:**
  - `data/cleaned_telco.csv`: Cleaned dataset used for modeling.
- **Plots:**
  - Stored in `plots/` folder.

---

## Screenshots

**Dashboard Input Example:**  

![Dashboard Input](./plots/dashboard_input.png)

**Dashboard Prediction Output:**  

![Dashboard Output](./plots/dashboard_output.png)

**Batch Prediction Example:**  

![Batch Prediction Excel](./plots/batch_prediction_excel.png)

---

## Conclusion

This project demonstrates an end-to-end workflow for customer churn prediction, from data cleaning and EDA to model building, evaluation, and interactive predictions. Insights from the model can guide retention strategies, while batch predictions and dashboards provide practical applications for real-world use.

---

**Author:** Serena Khan  
**Date:** October 2025
