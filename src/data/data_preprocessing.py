import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder


class DataPreprocessor:
    """Preprocess data for modeling."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = "mean") -> pd.DataFrame:
        """Handle missing values."""
        df = df.copy()
        
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype in ["float64", "int64"]:
                    if strategy == "mean":
                        df[col].fillna(df[col].mean(), inplace=True)
                    elif strategy == "median":
                        df[col].fillna(df[col].median(), inplace=True)
                else:
                    df[col].fillna(df[col].mode()[0], inplace=True)
        
        return df
    
    def encode_categorical(self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        """Encode categorical variables."""
        df = df.copy()
        
        for col in columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        
        return df
    
    def scale_features(self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        """Scale numerical features."""
        df = df.copy()
        df[columns] = self.scaler.fit_transform(df[columns])
        return df
    
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate rows."""
        return df.drop_duplicates()
    
    def remove_outliers(self, df: pd.DataFrame, columns: list, threshold: float = 3.0) -> pd.DataFrame:
        """Remove outliers using z-score."""
        df = df.copy()
        
        for col in columns:
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            df = df[z_scores < threshold]
        
        return df
