"""
Model Evaluation Pipeline
Handles model evaluation and performance metrics calculation.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger


class ModelEvaluator:
    """
    Handles model evaluation and metrics computation.
    """
    
    def __init__(self, config: dict):
        """
        Initialize the evaluator with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = AgentLogger.get_logger()
        
    def evaluate_model(self, model: object, X_test: pd.DataFrame, 
                      y_test: pd.Series) -> dict:
        """
        Evaluate model performance on test data.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.logger.info("Evaluating model performance...")
        
        y_pred = model.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'n_samples': len(y_test)
        }
        
        self.logger.info(f"Evaluation complete - Accuracy: {metrics['accuracy']:.4f}, "
                        f"F1: {metrics['f1_score']:.4f}")
        
        return metrics
    
    def get_classification_report(self, model: object, X_test: pd.DataFrame,
                                 y_test: pd.Series) -> str:
        """
        Generate detailed classification report.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            
        Returns:
            Classification report as string
        """
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred)
        
        self.logger.info("Classification report generated")
        
        return report
    
    def get_confusion_matrix(self, model: object, X_test: pd.DataFrame,
                           y_test: pd.Series) -> np.ndarray:
        """
        Generate confusion matrix.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            
        Returns:
            Confusion matrix as numpy array
        """
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        self.logger.info("Confusion matrix generated")
        
        return cm
    
    def compare_models(self, metrics1: dict, metrics2: dict) -> dict:
        """
        Compare two model evaluation results.
        
        Args:
            metrics1: First model metrics
            metrics2: Second model metrics
            
        Returns:
            Dictionary with comparison results
        """
        comparison = {
            'accuracy_diff': metrics2['accuracy'] - metrics1['accuracy'],
            'f1_diff': metrics2['f1_score'] - metrics1['f1_score'],
            'better_model': 'model2' if metrics2['accuracy'] > metrics1['accuracy'] else 'model1'
        }
        
        self.logger.info(f"Model comparison: Accuracy diff = {comparison['accuracy_diff']:.4f}, "
                        f"Better model = {comparison['better_model']}")
        
        return comparison
