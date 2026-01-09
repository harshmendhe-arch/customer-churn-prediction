import pandas as pd
from pathlib import Path


class DataLoader:
    """Load data from various sources."""
    
    def __init__(self, data_path: str = "data/raw"):
        self.data_path = Path(data_path)
    
    def load_csv(self, filename: str) -> pd.DataFrame:
        """Load CSV file."""
        filepath = self.data_path / filename
        return pd.read_csv(filepath)
    
    def load_excel(self, filename: str, sheet_name: str = None) -> pd.DataFrame:
        """Load Excel file."""
        filepath = self.data_path / filename
        return pd.read_excel(filepath, sheet_name=sheet_name)
    
    def save_processed(self, df: pd.DataFrame, filename: str) -> None:
        """Save processed data."""
        output_path = Path("data/processed") / filename
        df.to_csv(output_path, index=False)
        print(f"Saved to {output_path}")
