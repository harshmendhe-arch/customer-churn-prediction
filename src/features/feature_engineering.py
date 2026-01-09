import pandas as pd
import numpy as np


class FeatureEngineer:
    """Create and transform features."""
    
    def __init__(self):
        self.feature_names = []
    
    def create_tenure_groups(self, df: pd.DataFrame, tenure_col: str = "tenure") -> pd.DataFrame:
        """Create tenure group categories."""
        df = df.copy()
        
        bins = [0, 12, 24, 48, 72, np.inf]
        labels = ["0-1 Year", "1-2 Years", "2-4 Years", "4-6 Years", "6+ Years"]
        
        df["tenure_group"] = pd.cut(df[tenure_col], bins=bins, labels=labels)
        
        return df
    
    def create_interaction_features(self, df: pd.DataFrame, col1: str, col2: str) -> pd.DataFrame:
        """Create interaction features."""
        df = df.copy()
        
        feature_name = f"{col1}_x_{col2}"
        df[feature_name] = df[col1] * df[col2]
        self.feature_names.append(feature_name)
        
        return df
    
    def create_ratio_features(self, df: pd.DataFrame, numerator: str, denominator: str) -> pd.DataFrame:
        """Create ratio features."""
        df = df.copy()
        
        feature_name = f"{numerator}_per_{denominator}"
        df[feature_name] = df[numerator] / (df[denominator] + 1e-8)
        self.feature_names.append(feature_name)
        
        return df
    
    def create_aggregated_features(self, df: pd.DataFrame, group_col: str, agg_col: str) -> pd.DataFrame:
        """Create aggregated features."""
        df = df.copy()
        
        agg_features = df.groupby(group_col)[agg_col].agg(["mean", "std", "min", "max"])
        agg_features.columns = [f"{agg_col}_{stat}_by_{group_col}" for stat in ["mean", "std", "min", "max"]]
        
        df = df.merge(agg_features, on=group_col, how="left")
        
        return df
    
    def select_features(self, df: pd.DataFrame, target: str, threshold: float = 0.01) -> list:
        """Select features based on correlation."""
        correlations = df.corr()[target].abs().sort_values(ascending=False)
        selected = correlations[correlations > threshold].index.tolist()
        selected.remove(target)
        
        return selected
