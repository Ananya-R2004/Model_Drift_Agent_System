"""
Drift Detection Agent
Detects data drift and concept drift using multiple statistical tests.
Includes KL Divergence, Jensen-Shannon Distance, Wasserstein Distance, and KS test.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Tuple, List
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger
from utils.drift_metrics import DriftMetrics
from notifications.email_alerts import EmailAlertService
from notifications.sms_alerts import SMSAlertService


class DriftDetectionAgent:
    """
    Detects data drift and performance drift using multiple statistical methods.
    Uses KS test, KL Divergence, Jensen-Shannon, Wasserstein, and PSI.
    Sends alerts via email and SMS when drift is detected.
    """
    
    def __init__(self, config: dict):
        """
        Initialize the drift detection agent.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = AgentLogger.get_logger()
        self.reference_data = None
        self.drift_detected = False
        
        self.drift_metrics = DriftMetrics(config)
        self.email_service = EmailAlertService(config)
        self.sms_service = SMSAlertService(config)
        
    def set_reference_data(self, X_reference: pd.DataFrame) -> None:
        """
        Set reference data for drift comparison.
        
        Args:
            X_reference: Reference (baseline) feature data
        """
        self.reference_data = X_reference
        self.logger.info(f"Reference data set: {X_reference.shape[0]} samples")
    
    def detect_data_drift(self, X_current: pd.DataFrame) -> Dict:
        """
        Detect data drift using Kolmogorov-Smirnov test.
        
        Args:
            X_current: Current feature data
            
        Returns:
            Dictionary containing drift detection results
        """
        if self.reference_data is None:
            raise ValueError("Reference data not set. Call set_reference_data() first.")
        
        self.logger.info("Running data drift detection...")
        
        ks_threshold = self.config['drift_detection']['ks_test_threshold']
        drift_features = []
        ks_statistics = {}
        
        for col in X_current.columns:
            statistic, p_value = stats.ks_2samp(
                self.reference_data[col],
                X_current[col]
            )
            
            ks_statistics[col] = {
                'statistic': statistic,
                'p_value': p_value,
                'drift_detected': p_value < ks_threshold
            }
            
            if p_value < ks_threshold:
                drift_features.append(col)
        
        drift_detected = len(drift_features) > 0
        
        results = {
            'drift_detected': drift_detected,
            'n_drifted_features': len(drift_features),
            'drifted_features': drift_features,
            'ks_statistics': ks_statistics
        }
        
        if drift_detected:
            self.logger.warning(
                f"Data drift detected in {len(drift_features)} features: {drift_features}"
            )
        else:
            self.logger.info("No significant data drift detected")
        
        return results
    
    def detect_advanced_drift(self, X_current: pd.DataFrame) -> Dict:
        """
        Detect data drift using multiple statistical tests.
        Includes KL Divergence, Jensen-Shannon, Wasserstein, and PSI.
        
        Args:
            X_current: Current feature data
            
        Returns:
            Dictionary with comprehensive drift metrics per feature
        """
        if self.reference_data is None:
            raise ValueError("Reference data not set. Call set_reference_data() first.")
        
        self.logger.info("Running advanced drift detection with multiple metrics...")
        
        feature_metrics = {}
        drift_features = []
        
        for col in X_current.columns:
            ref_values = self.reference_data[col].values
            cur_values = X_current[col].values
            
            combined_score, details = self.drift_metrics.calculate_combined_drift_score(
                ref_values, cur_values
            )
            
            feature_metrics[col] = {
                'kl_divergence': details['metrics']['kl_divergence'],
                'jensen_shannon': details['metrics']['jensen_shannon'],
                'wasserstein': details['metrics']['wasserstein'],
                'psi': details['metrics']['psi'],
                'combined_score': combined_score,
                'drift_flags': details['drift_flags'],
                'any_drift': details['any_drift']
            }
            
            if details['any_drift']:
                drift_features.append(col)
        
        overall_drift = len(drift_features) > 0
        
        results = {
            'drift_detected': overall_drift,
            'n_drifted_features': len(drift_features),
            'drifted_features': drift_features,
            'feature_metrics': feature_metrics
        }
        
        if overall_drift:
            self.logger.warning(
                f"Advanced drift detection: {len(drift_features)} features with drift"
            )
            for feature in drift_features:
                metrics = feature_metrics[feature]
                self.logger.warning(
                    f"  {feature}: KL={metrics['kl_divergence']:.4f}, "
                    f"JS={metrics['jensen_shannon']:.4f}, "
                    f"WS={metrics['wasserstein']:.4f}, "
                    f"PSI={metrics['psi']:.4f}"
                )
        else:
            self.logger.info("No drift detected in advanced metrics")
        
        return results
    
    def detect_performance_drift(self, baseline_accuracy: float, 
                                current_accuracy: float) -> bool:
        """
        Detect performance drift based on accuracy degradation.
        
        Args:
            baseline_accuracy: Baseline model accuracy
            current_accuracy: Current model accuracy
            
        Returns:
            True if performance drift detected, False otherwise
        """
        threshold = self.config['drift_detection']['performance_threshold']
        degradation = baseline_accuracy - current_accuracy
        
        drift_detected = degradation > threshold
        
        if drift_detected:
            self.logger.warning(
                f"Performance drift detected! "
                f"Baseline: {baseline_accuracy:.4f}, "
                f"Current: {current_accuracy:.4f}, "
                f"Degradation: {degradation:.4f}"
            )
        else:
            self.logger.info(
                f"No performance drift. Degradation: {degradation:.4f} < Threshold: {threshold}"
            )
        
        return drift_detected
    
    def detect_drift(self, X_current: pd.DataFrame, baseline_accuracy: float,
                    current_accuracy: float) -> Dict:
        """
        Comprehensive drift detection (data + performance + advanced metrics).
        
        Args:
            X_current: Current feature data
            baseline_accuracy: Baseline accuracy
            current_accuracy: Current accuracy
            
        Returns:
            Dictionary with comprehensive drift detection results
        """
        self.logger.info("Starting comprehensive drift detection...")
        
        data_drift_results = self.detect_data_drift(X_current)
        
        advanced_drift_results = self.detect_advanced_drift(X_current)
        
        performance_drift = self.detect_performance_drift(
            baseline_accuracy, current_accuracy
        )
        
        overall_drift = (
            data_drift_results['drift_detected'] or 
            advanced_drift_results['drift_detected'] or 
            performance_drift
        )
        
        results = {
            'overall_drift_detected': overall_drift,
            'data_drift_detected': data_drift_results['drift_detected'],
            'advanced_drift_detected': advanced_drift_results['drift_detected'],
            'performance_drift_detected': performance_drift,
            'data_drift_details': data_drift_results,
            'advanced_drift_details': advanced_drift_results,
            'baseline_accuracy': baseline_accuracy,
            'current_accuracy': current_accuracy,
            'accuracy_degradation': baseline_accuracy - current_accuracy
        }
        
        if overall_drift:
            self.drift_detected = True
            self.logger.warning("DRIFT DETECTED - Retraining recommended")
            self._send_drift_alerts(results)
        else:
            self.logger.info("No drift detected - Model performing normally")
        
        return results
    
    def _send_drift_alerts(self, drift_results: Dict) -> None:
        """
        Send alerts when drift is detected.
        
        Args:
            drift_results: Drift detection results
        """
        alerts_config = self.config.get('notifications', {}).get('alerts', {})
        
        if not alerts_config.get('on_drift_detected', True):
            return
        
        drifted_features = drift_results.get('data_drift_details', {}).get('drifted_features', [])
        advanced_details = drift_results.get('advanced_drift_details', {})
        
        alert_message = (
            f"Drift detected in {len(drifted_features)} features: "
            f"{', '.join(drifted_features[:3])}{'...' if len(drifted_features) > 3 else ''}\n"
            f"Performance: {drift_results['current_accuracy']:.4f} "
            f"(baseline: {drift_results['baseline_accuracy']:.4f})"
        )
        
        if advanced_details.get('feature_metrics'):
            for feature in drifted_features[:2]:
                if feature in advanced_details['feature_metrics']:
                    metrics = advanced_details['feature_metrics'][feature]
                    alert_message += f"\n  {feature}: PSI={metrics['psi']:.3f}"
        
        self.email_service.send_email_alert(
            subject="Drift Detected in ML Model",
            message=alert_message
        )
        
        sms_message = f"MLOps Alert: Drift detected! {len(drifted_features)} features affected."
        self.sms_service.send_sms_alert(sms_message)
    
    def calculate_psi(self, reference: np.ndarray, current: np.ndarray, 
                     bins: int = 10) -> float:
        """
        Calculate Population Stability Index (PSI).
        
        Args:
            reference: Reference data distribution
            current: Current data distribution
            bins: Number of bins for discretization
            
        Returns:
            PSI value
        """
        return self.drift_metrics.psi(reference, current, bins)
    
    def is_drift_detected(self) -> bool:
        """
        Check if drift has been detected.
        
        Returns:
            True if drift detected, False otherwise
        """
        return self.drift_detected
