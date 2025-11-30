"""
Retraining Agent
Handles automatic model retraining when drift is detected.
Sends notifications on retraining start and completion.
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
from notifications.email_alerts import EmailAlertService
from notifications.sms_alerts import SMSAlertService


class RetrainingAgent:
    """
    Manages model retraining workflow including data preprocessing,
    training, evaluation, and versioning.
    Sends notifications on key events.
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
        
        self.email_service = EmailAlertService(config)
        self.sms_service = SMSAlertService(config)
        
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
        
        self._send_retraining_start_alert()
        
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
        
        self._send_retraining_complete_alert(results)
        
        return results
    
    def _send_retraining_start_alert(self) -> None:
        """Send alert when retraining starts."""
        alerts_config = self.config.get('notifications', {}).get('alerts', {})
        
        if not alerts_config.get('on_retraining_start', True):
            return
        
        message = (
            f"Model retraining has been initiated.\n"
            f"Dataset: {self.config['data']['dataset_name']}\n"
            f"Current Version: {self.current_version}\n"
            f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        
        self.email_service.send_email_alert(
            subject="Model Retraining Started",
            message=message
        )
        
        self.sms_service.send_sms_alert(
            f"MLOps: Retraining started for model v{self.current_version}"
        )
    
    def _send_retraining_complete_alert(self, results: Dict) -> None:
        """
        Send alert when retraining completes.
        
        Args:
            results: Retraining results
        """
        alerts_config = self.config.get('notifications', {}).get('alerts', {})
        
        if not alerts_config.get('on_retraining_complete', True):
            return
        
        test_accuracy = results['test_metrics']['accuracy']
        test_f1 = results['test_metrics']['f1_score']
        
        message = (
            f"Model retraining completed successfully!\n\n"
            f"New Version: {results['version']}\n"
            f"Test Accuracy: {test_accuracy:.4f}\n"
            f"Test F1 Score: {test_f1:.4f}\n"
            f"Model Path: {results['model_path']}\n"
            f"Timestamp: {results['timestamp']}"
        )
        
        self.email_service.send_email_alert(
            subject="Model Retraining Completed Successfully",
            message=message
        )
        
        self.sms_service.send_sms_alert(
            f"MLOps: Model v{results['version']} trained! Acc={test_accuracy:.3f}"
        )
    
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
        
        self._send_retraining_start_alert()
        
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
        
        self._send_retraining_complete_alert(results)
        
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
