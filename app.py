import streamlit as st
import pandas as pd
import os
import sys

# Add project root to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from src.preprocessing import preprocess_data
from src.inference import load_model, make_predictions

# Page Config
st.set_page_config(page_title="Telco Customer Churn Prediction", layout="wide")

# Title
st.title("📱 Telco Customer Churn Prediction")
st.markdown("Enter customer details below to predict the likelihood of churn.")

# Paths
models_folder = os.path.join(BASE_DIR, 'models')
model_file = os.path.join(models_folder, 'rf_model.pkl')
scaler_file = os.path.join(models_folder, 'scaler.pkl')
columns_file = os.path.join(models_folder, 'X_columns.pkl')

# Load Resources
@st.cache_resource
def load_resources():
    try:
        model = load_model(model_file)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

rf_model = load_resources()

from streamlit_option_menu import option_menu

# Sidebar for Mode Selection
with st.sidebar:
    mode = option_menu(
        "Navigation", 
        ["Single Prediction", "Batch Prediction"],
        icons=['person', 'cloud-upload'],
        menu_icon="cast", 
        default_index=0
    )

if rf_model:
    if mode == "Single Prediction":
        st.header("Single Customer Prediction")
        # Input Form
        with st.form("churn_form"):
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
                partner = st.selectbox("Partner", ["Yes", "No"])
                dependents = st.selectbox("Dependents", ["Yes", "No"])
                
            with col2:
                tenure = st.slider("Tenure (months)", 0, 72, 12)
                phone = st.selectbox("Phone Service", ["Yes", "No"])
                multiline = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
                internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
                
            with col3:
                security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
                backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
                device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
                tech = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
                
            with col4:
                tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
                movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
                
            col5, col6, col7 = st.columns(3)
            with col5:
                payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
            with col6:
                monthly = st.number_input("Monthly Charges", min_value=0.0, value=50.0, step=0.5)
            with col7:
                total = st.number_input("Total Charges", min_value=0.0, value=500.0, step=1.0)

            submit = st.form_submit_button("Predict Churn")

        if submit:
            # Create input dataframe
            input_data = {
                'gender': gender,
                'SeniorCitizen': senior,
                'Partner': partner,
                'Dependents': dependents,
                'tenure': tenure,
                'PhoneService': phone,
                'MultipleLines': multiline,
                'InternetService': internet,
                'OnlineSecurity': security,
                'OnlineBackup': backup,
                'DeviceProtection': device,
                'TechSupport': tech,
                'StreamingTV': tv,
                'StreamingMovies': movies,
                'Contract': contract,
                'PaperlessBilling': paperless,
                'PaymentMethod': payment,
                'MonthlyCharges': monthly,
                'TotalCharges': total
            }
            
            df = pd.DataFrame([input_data])
            
            # Preprocess
            try:
                df_processed = preprocess_data(df, columns_file, scaler_file)
                
                # Predict
                prediction = make_predictions(rf_model, df_processed)
                result = prediction.iloc[0]
                
                st.divider()
                if result == "Yes":
                    st.error(f"⚠️ Prediction: **Churn**")
                    st.write("This customer is likely to churn.")
                else:
                    st.success(f"✅ Prediction: **No Churn**")
                    st.write("This customer is likely to stay.")
                    
            except Exception as e:
                st.error(f"An error occurred during processing: {e}")

    elif mode == "Batch Prediction":
        st.header("Batch Prediction")
        st.write("Upload a CSV or Excel file containing customer data.")
        
        uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx"])
        
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    df = pd.read_excel(uploaded_file)
                
                st.write("### Data Preview")
                st.dataframe(df.head())
                
                if st.button("Predict for All Customers"):
                    with st.spinner("Processing..."):
                        # Preprocess
                        df_processed = preprocess_data(df, columns_file, scaler_file)
                        
                        # Predict
                        predictions = make_predictions(rf_model, df_processed)
                        
                        # Add predictions to original dataframe
                        df_results = df.copy()
                        df_results['Churn_Prediction'] = predictions
                        
                        st.success("✅ Prediction Complete!")
                        
                        st.write("### Results Preview")
                        st.dataframe(df_results.head())
                        
                        # Download button
                        csv = df_results.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="Download Predictions as CSV",
                            data=csv,
                            file_name='churn_predictions.csv',
                            mime='text/csv',
                        )
                        
            except Exception as e:
                st.error(f"An error occurred: {e}")

else:
    st.warning("Model could not be loaded. Please check the model files.")
