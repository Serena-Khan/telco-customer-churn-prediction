import joblib
import pandas as pd

def load_model(model_path):
    """
    Loads the trained model from disk.
    
    Args:
        model_path (str): Path to the model file.
        
    Returns:
        object: Loaded model.
    """
    return joblib.load(model_path)

def make_predictions(model, data):
    """
    Generates predictions using the loaded model.
    
    Args:
        model (object): Trained model.
        data (pd.DataFrame): Preprocessed input data.
        
    Returns:
        pd.Series: Predictions mapped to labels (Yes/No).
    """
    predictions = model.predict(data)
    # Map 0/1 to No/Yes if the model returns 0/1, assuming standard binary classification
    # The original script mapped 0->No, 1->Yes.
    return pd.Series(predictions).map({0: 'No', 1: 'Yes'})
