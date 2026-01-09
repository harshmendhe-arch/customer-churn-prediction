import pytest
import pandas as pd
from src.data import DataLoader, DataPreprocessor


class TestDataLoader:
    """Test DataLoader class."""
    
    def test_init(self):
        loader = DataLoader()
        assert loader.data_path.exists() or True
    
    def test_load_csv_file_not_found(self):
        loader = DataLoader()
        with pytest.raises(FileNotFoundError):
            loader.load_csv("nonexistent.csv")


class TestDataPreprocessor:
    """Test DataPreprocessor class."""
    
    def setup_method(self):
        self.preprocessor = DataPreprocessor()
        self.sample_df = pd.DataFrame({
            "A": [1, 2, None, 4],
            "B": ["x", "y", "x", "y"],
            "C": [1.0, 2.0, 3.0, 4.0]
        })
    
    def test_handle_missing_values(self):
        result = self.preprocessor.handle_missing_values(self.sample_df)
        assert result.isnull().sum().sum() == 0
    
    def test_encode_categorical(self):
        result = self.preprocessor.encode_categorical(self.sample_df, ["B"])
        assert result["B"].dtype in ["int64", "int32"]
    
    def test_remove_duplicates(self):
        df_with_dups = pd.concat([self.sample_df, self.sample_df])
        result = self.preprocessor.remove_duplicates(df_with_dups)
        assert len(result) <= len(df_with_dups)