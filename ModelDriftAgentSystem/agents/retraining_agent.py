"""
Retraining Agent
Handles automatic model retraining when drift is detected.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger
from pipeline.preprocess import DataPreprocessor
from pipeline.train import ModelTrainer
from pipeline.evaluate import ModelEvaluator


class RetrainingAgent:
    """
    Manages model retraining workflow including data preprocessing,
    training, evaluation, and versioning.
    """
    
    def __init__(self, config: dict):
        """
        Initialize the retraining agent.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = AgentLogger.get_logger()
        self.preprocessor = DataPreprocessor(config)
        self.trainer = ModelTrainer(config)
        self.evaluator = ModelEvaluator(config)
        self.current_version = config['model']['baseline_version']
        
    def retrain_model(self, dataset_name: Optional[str] = None) -> Dict:
        """
        Execute complete retraining pipeline.
        
        Args:
            dataset_name: Dataset to use for retraining (optional)
            
        Returns:
            Dictionary containing retraining results
        """
        self.logger.info("=" * 60)
        self.logger.info("RETRAINING INITIATED")
        self.logger.info("=" * 60)
        
        X_train, X_test, y_train, y_test = self.preprocessor.load_and_preprocess(dataset_name)
        
        train_metrics = self.trainer.train_model(X_train, y_train, X_test, y_test)
        
        test_metrics = self.evaluator.evaluate_model(
            self.trainer.get_model(), X_test, y_test
        )
        
        self.current_version += 1
        model_path = self.trainer.save_model(version=self.current_version)
        
        results = {
            'version': self.current_version,
            'model_path': model_path,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'timestamp': datetime.now().isoformat()
        }
        
        self.logger.info("=" * 60)
        self.logger.info(f"RETRAINING COMPLETED - Version: {self.current_version}")
        self.logger.info(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        self.logger.info(f"Model saved: {model_path}")
        self.logger.info("=" * 60)
        
        return results
    
    def retrain_with_new_data(self, X_new: pd.DataFrame, y_new: pd.Series,
                             X_val: pd.DataFrame, y_val: pd.Series) -> Dict:
        """
        Retrain model with new incoming data.
        
        Args:
            X_new: New training features
            y_new: New training target
            X_val: Validation features
            y_val: Validation target
            
        Returns:
            Dictionary containing retraining results
        """
        self.logger.info("Retraining with new data...")
        
        X_new_scaled = self.preprocessor.transform_new_data(X_new)
        X_val_scaled = self.preprocessor.transform_new_data(X_val)
        
        train_metrics = self.trainer.train_model(X_new_scaled, y_new, X_val_scaled, y_val)
        
        test_metrics = self.evaluator.evaluate_model(
            self.trainer.get_model(), X_val_scaled, y_val
        )
        
        self.current_version += 1
        model_path = self.trainer.save_model(version=self.current_version)
        
        results = {
            'version': self.current_version,
            'model_path': model_path,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'timestamp': datetime.now().isoformat()
        }
        
        self.logger.info(f"Retraining complete - New version: {self.current_version}")
        
        return results
    
    def get_current_version(self) -> int:
        """
        Get the current model version number.
        
        Returns:
            Current version number
        """
        return self.current_version
    
    def compare_with_previous(self, new_metrics: Dict, old_metrics: Dict) -> Dict:
        """
        Compare new model with previous version.
        
        Args:
            new_metrics: New model metrics
            old_metrics: Old model metrics
            
        Returns:
            Comparison results
        """
        comparison = self.evaluator.compare_models(old_metrics, new_metrics)
        
        self.logger.info(
            f"Model comparison - Accuracy improvement: {comparison['accuracy_diff']:.4f}"
        )
        
        return comparison
