"""
Monitoring Agent
Continuously monitors model performance and tracks metrics.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import joblib
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger
from pipeline.evaluate import ModelEvaluator


class MonitoringAgent:
    """
    Monitors deployed model performance and detects degradation.
    Tracks rolling metrics and alerts when performance drops.
    """
    
    def __init__(self, config: dict):
        """
        Initialize the monitoring agent.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = AgentLogger.get_logger()
        self.evaluator = ModelEvaluator(config)
        self.model = None
        self.performance_history: List[Dict] = []
        self.baseline_accuracy = config['monitoring'].get('baseline_accuracy')
        
    def load_model(self, model_path: str = None) -> None:
        """
        Load the deployed model for monitoring.
        
        Args:
            model_path: Path to model file
        """
        if model_path is None:
            model_path = self.config['model']['path']
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model = joblib.load(model_path)
        self.logger.info(f"Model loaded for monitoring: {model_path}")
    
    def monitor_performance(self, X_new: pd.DataFrame, y_new: pd.Series) -> Dict:
        """
        Monitor model performance on new incoming data.
        
        Args:
            X_new: New feature data
            y_new: New target data
            
        Returns:
            Dictionary containing performance metrics
        """
        if self.model is None:
            raise ValueError("No model loaded. Call load_model() first.")
        
        metrics = self.evaluator.evaluate_model(self.model, X_new, y_new)
        
        self.performance_history.append({
            'accuracy': metrics['accuracy'],
            'f1_score': metrics['f1_score'],
            'n_samples': metrics['n_samples']
        })
        
        self.logger.info(f"Performance monitored - Accuracy: {metrics['accuracy']:.4f}, "
                        f"F1: {metrics['f1_score']:.4f}")
        
        return metrics
    
    def check_performance_degradation(self, current_metrics: Dict) -> bool:
        """
        Check if performance has degraded below acceptable threshold.
        
        Args:
            current_metrics: Current performance metrics
            
        Returns:
            True if degradation detected, False otherwise
        """
        if self.baseline_accuracy is None:
            self.logger.warning("No baseline accuracy set, cannot detect degradation")
            return False
        
        current_accuracy = current_metrics['accuracy']
        threshold = self.config['drift_detection']['performance_threshold']
        
        degradation = self.baseline_accuracy - current_accuracy
        
        if degradation > threshold:
            self.logger.warning(
                f"Performance degradation detected! "
                f"Baseline: {self.baseline_accuracy:.4f}, "
                f"Current: {current_accuracy:.4f}, "
                f"Drop: {degradation:.4f}"
            )
            return True
        
        self.logger.info(f"Performance within acceptable range: {current_accuracy:.4f}")
        return False
    
    def set_baseline_accuracy(self, accuracy: float) -> None:
        """
        Set the baseline accuracy for comparison.
        
        Args:
            accuracy: Baseline accuracy value
        """
        self.baseline_accuracy = accuracy
        self.config['monitoring']['baseline_accuracy'] = accuracy
        self.logger.info(f"Baseline accuracy set to: {accuracy:.4f}")
    
    def get_rolling_accuracy(self, window_size: int = None) -> float:
        """
        Calculate rolling average accuracy over recent predictions.
        
        Args:
            window_size: Number of recent samples to consider
            
        Returns:
            Rolling average accuracy
        """
        if not self.performance_history:
            return 0.0
        
        if window_size is None:
            window_size = self.config['drift_detection']['window_size']
        
        recent_metrics = self.performance_history[-window_size:]
        rolling_acc = np.mean([m['accuracy'] for m in recent_metrics])
        
        return rolling_acc
    
    def get_performance_history(self) -> List[Dict]:
        """
        Get the complete performance history.
        
        Returns:
            List of performance metric dictionaries
        """
        return self.performance_history
    
    def reset_history(self) -> None:
        """Reset the performance history."""
        self.performance_history = []
        self.logger.info("Performance history reset")
