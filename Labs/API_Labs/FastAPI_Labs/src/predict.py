import os
from functools import lru_cache

import joblib

# Resolve the model path from this file's location, so the API works from any working directory
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "iris_model.pkl")
CLASS_NAMES = ["setosa", "versicolor", "virginica"]

@lru_cache(maxsize=1)
def load_model():
    """Load the model from disk once and reuse it for every request."""
    return joblib.load(MODEL_PATH)

def predict_data(X):
    """
    Predict the class labels for the input data.
    Args:
        X (numpy.ndarray): Input data for which predictions are to be made.
    Returns:
        y_pred (numpy.ndarray): Predicted class labels.
    """
    return load_model().predict(X)

def predict_proba(X):
    """
    Predict the probability of each class for the input data.
    Args:
        X (numpy.ndarray): Input data for which predictions are to be made.
    Returns:
        probabilities (numpy.ndarray): One row per sample, one column per class.
    """
    return load_model().predict_proba(X)
