import pandas as pd
import joblib

def preprocess_data(df, columns_file, scaler_file):
    """
    Preprocesses the input dataframe for prediction.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        columns_file (str): Path to the X_columns.pkl file.
        scaler_file (str): Path to the scaler.pkl file.
        
    Returns:
        pd.DataFrame: Preprocessed dataframe ready for the model.
    """
    # Copy dataset to avoid modifying original
    df_input = df.copy()
    
    # Load artifacts
    X_columns = joblib.load(columns_file)
    scaler = joblib.load(scaler_file)

    # Binary encoding
    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 
                   'PaperlessBilling','OnlineSecurity','OnlineBackup',
                   'DeviceProtection','TechSupport','StreamingTV','StreamingMovies']

    for col in binary_cols:
        if col in df_input.columns:
            df_input[col] = df_input[col].map({'Yes':1,'No':0,'Female':0,'Male':1})

    # One-hot encoding for multi-class columns
    # Note: In production, we should ideally use a saved OneHotEncoder. 
    # But following the original script's logic for now which uses get_dummies.
    # This might be risky if new categories appear, but we align with X_columns later.
    df_input = pd.get_dummies(df_input)

    # Add missing dummy columns
    for col in X_columns:
        if col not in df_input.columns:
            df_input[col] = 0

    # Reorder columns to match training data
    df_input = df_input[X_columns]

    # Scale numerical features
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    # Ensure num_cols exist
    for col in num_cols:
        if col not in df_input.columns:
             # Handle missing numerical columns if necessary, or let it fail/warn
             pass 
             
    df_input[num_cols] = scaler.transform(df_input[num_cols])
    
    return df_input
