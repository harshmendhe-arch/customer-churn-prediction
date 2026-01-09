import pytest
import pandas as pd
import numpy as np
from src.models import ModelTrainer, ModelPredictor


class TestModelTrainer:
    """Test ModelTrainer class."""
    
    def setup_method(self):
        self.trainer = ModelTrainer(model_type="random_forest")
        np.random.seed(42)
        self.X = pd.DataFrame(np.random.rand(100, 5), columns=[f"f{i}" for i in range(5)])
        self.y = pd.Series(np.random.randint(0, 2, 100))
    
    def test_init(self):
        assert self.trainer.model is not None
    
    def test_split_data(self):
        X_train, X_test, y_train, y_test = self.trainer.split_data(self.X, self.y)
        assert len(X_train) == 80
        assert len(X_test) == 20
    
    def test_train(self):
        X_train, X_test, y_train, y_test = self.trainer.split_data(self.X, self.y)
        self.trainer.train(X_train, y_train)
        assert hasattr(self.trainer.model, "predict")
    
    def test_evaluate(self):
        X_train, X_test, y_train, y_test = self.trainer.split_data(self.X, self.y)
        self.trainer.train(X_train, y_train)
        metrics = self.trainer.evaluate(X_test, y_test)
        
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1_score" in metrics
        assert "roc_auc" in metrics