import pandas as pd
import numpy as np
import joblib
from pathlib import Path


class ModelPredictor:
    """Make predictions using trained model."""
    
    def __init__(self, model_path: str = None):
        self.model = None
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path: str) -> None:
        """Load trained model."""
        path = Path(model_path)
        self.model = joblib.load(path)
        print(f"Model loaded from {path}")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if self.model is None:
            raise ValueError("No model loaded. Call load_model() first.")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities."""
        if self.model is None:
            raise ValueError("No model loaded. Call load_model() first.")
        
        return self.model.predict_proba(X)
    
    def predict_single(self, features: dict) -> dict:
        """Predict for single observation."""
        df = pd.DataFrame([features])
        
        prediction = self.predict(df)[0]
        probability = self.predict_proba(df)[0]
        
        return {
            "prediction": int(prediction),
            "churn_probability": float(probability[1]),
            "no_churn_probability": float(probability[0])
        }
