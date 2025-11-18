"""
Model Training Pipeline
Handles model training, validation, and saving.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger


class ModelTrainer:
    """
    Handles model training and persistence.
    """
    
    def __init__(self, config: dict):
        """
        Initialize the trainer with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = AgentLogger.get_logger()
        self.model = None
        
    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series,
                   X_val: pd.DataFrame = None, y_val: pd.Series = None) -> dict:
        """
        Train a machine learning model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            
        Returns:
            Dictionary containing training metrics
        """
        self.logger.info("Starting model training...")
        
        self.model = RandomForestClassifier(
            n_estimators=self.config['training']['n_estimators'],
            max_depth=self.config['training']['max_depth'],
            random_state=self.config['training']['random_state'],
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        train_pred = self.model.predict(X_train)
        train_accuracy = accuracy_score(y_train, train_pred)
        train_f1 = f1_score(y_train, train_pred, average='weighted')
        
        self.logger.info(f"Training completed - Accuracy: {train_accuracy:.4f}, F1: {train_f1:.4f}")
        
        metrics = {
            'train_accuracy': train_accuracy,
            'train_f1': train_f1,
            'timestamp': datetime.now().isoformat()
        }
        
        if X_val is not None and y_val is not None:
            val_pred = self.model.predict(X_val)
            val_accuracy = accuracy_score(y_val, val_pred)
            val_f1 = f1_score(y_val, val_pred, average='weighted')
            
            metrics['val_accuracy'] = val_accuracy
            metrics['val_f1'] = val_f1
            
            self.logger.info(f"Validation - Accuracy: {val_accuracy:.4f}, F1: {val_f1:.4f}")
        
        return metrics
    
    def save_model(self, model_path: str = None, version: int = None) -> str:
        """
        Save the trained model to disk.
        
        Args:
            model_path: Path to save the model (overrides config)
            version: Model version number (for versioning)
            
        Returns:
            Path where model was saved
        """
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")
        
        if model_path is None:
            model_path = self.config['model']['path']
        
        if version is not None:
            base_dir = os.path.dirname(model_path)
            prefix = self.config['model']['version_prefix']
            model_path = os.path.join(base_dir, f"{prefix}{version}.pkl")
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        joblib.dump(self.model, model_path)
        self.logger.info(f"Model saved to: {model_path}")
        
        return model_path
    
    def load_model(self, model_path: str = None) -> object:
        """
        Load a trained model from disk.
        
        Args:
            model_path: Path to the model file
            
        Returns:
            Loaded model object
        """
        if model_path is None:
            model_path = self.config['model']['path']
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.model = joblib.load(model_path)
        self.logger.info(f"Model loaded from: {model_path}")
        
        return self.model
    
    def get_model(self) -> object:
        """
        Get the current model instance.
        
        Returns:
            Current model object
        """
        return self.model
