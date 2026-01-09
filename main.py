"""Main entry point for Customer Churn Prediction."""

import pandas as pd
from src.data import DataLoader, DataPreprocessor
from src.features import FeatureEngineer
from src.models import ModelTrainer, ModelPredictor
from src.utils import setup_logging, load_config


def main():
    # Setup
    config = load_config("config/config.yaml")
    logger = setup_logging(
        log_file=config["logging"]["log_file"],
        level=config["logging"]["level"]
    )
    
    logger.info("Starting Customer Churn Prediction Pipeline")
    
    # Step 1: Load Data
    logger.info("Loading data...")
    loader = DataLoader(config["data"]["raw_path"])
    df = loader.load_csv(config["data"]["filename"])
    logger.info(f"Data loaded: {df.shape}")
    
    # Step 2: Preprocess Data
    logger.info("Preprocessing data...")
    preprocessor = DataPreprocessor()
    df = preprocessor.handle_missing_values(df)
    df = preprocessor.remove_duplicates(df)
    logger.info(f"Data preprocessed: {df.shape}")
    
    # Step 3: Feature Engineering
    logger.info("Engineering features...")
    engineer = FeatureEngineer()
    df = engineer.create_tenure_groups(df)
    logger.info("Features engineered")
    
    # Step 3b: Encode categorical variables after feature engineering
    categorical_cols = config["features"]["categorical_columns"] + ["tenure_group"]
    df = preprocessor.encode_categorical(df, categorical_cols)
    df = preprocessor.scale_features(df, config["features"]["numerical_columns"])
    
    # Step 4: Prepare Data
    target = config["features"]["target"]
    X = df.drop(columns=[target])
    y = df[target]
    
    # Step 5: Train Model
    logger.info("Training model...")
    trainer = ModelTrainer(model_type=config["model"]["type"])
    X_train, X_test, y_train, y_test = trainer.split_data(X, y, config["model"]["test_size"])
    trainer.train(X_train, y_train)
    
    # Step 6: Evaluate Model
    logger.info("Evaluating model...")
    metrics = trainer.evaluate(X_test, y_test)
    logger.info(f"Model Metrics: {metrics}")
    
    # Step 7: Save Model
    if config["training"]["save_model"]:
        trainer.save_model("churn_model.joblib")
        logger.info("Model saved")
    
    # Step 8: Feature Importance
    importance = trainer.get_feature_importance(X.columns.tolist())
    if importance is not None:
        logger.info(f"Top 5 Features:\n{importance.head()}")
    
    logger.info("Pipeline completed successfully!")
    
    return metrics


if __name__ == "__main__":
    main()
