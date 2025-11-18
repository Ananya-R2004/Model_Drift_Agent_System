"""
Drift Detection Agent
Detects data drift and concept drift using statistical tests.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Tuple, List
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger


class DriftDetectionAgent:
    """
    Detects data drift and performance drift using statistical methods.
    Uses Kolmogorov-Smirnov test and performance-based detection.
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
        Comprehensive drift detection (data + performance).
        
        Args:
            X_current: Current feature data
            baseline_accuracy: Baseline accuracy
            current_accuracy: Current accuracy
            
        Returns:
            Dictionary with comprehensive drift detection results
        """
        self.logger.info("Starting comprehensive drift detection...")
        
        data_drift_results = self.detect_data_drift(X_current)
        performance_drift = self.detect_performance_drift(
            baseline_accuracy, current_accuracy
        )
        
        overall_drift = data_drift_results['drift_detected'] or performance_drift
        
        results = {
            'overall_drift_detected': overall_drift,
            'data_drift_detected': data_drift_results['drift_detected'],
            'performance_drift_detected': performance_drift,
            'data_drift_details': data_drift_results,
            'baseline_accuracy': baseline_accuracy,
            'current_accuracy': current_accuracy,
            'accuracy_degradation': baseline_accuracy - current_accuracy
        }
        
        if overall_drift:
            self.drift_detected = True
            self.logger.warning("DRIFT DETECTED - Retraining recommended")
        else:
            self.logger.info("No drift detected - Model performing normally")
        
        return results
    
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
        ref_hist, bin_edges = np.histogram(reference, bins=bins)
        cur_hist, _ = np.histogram(current, bins=bin_edges)
        
        ref_percents = ref_hist / len(reference)
        cur_percents = cur_hist / len(current)
        
        ref_percents = np.where(ref_percents == 0, 0.0001, ref_percents)
        cur_percents = np.where(cur_percents == 0, 0.0001, cur_percents)
        
        psi = np.sum((cur_percents - ref_percents) * np.log(cur_percents / ref_percents))
        
        return psi
    
    def is_drift_detected(self) -> bool:
        """
        Check if drift has been detected.
        
        Returns:
            True if drift detected, False otherwise
        """
        return self.drift_detected
