"""
Drift Metrics Module
Advanced statistical tests for detecting data drift.
Includes KL Divergence, Jensen-Shannon Distance, and Wasserstein Distance.
"""

import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance, entropy
from typing import Dict, List, Tuple, Optional
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger


class DriftMetrics:
    """
    Collection of statistical metrics for drift detection.
    """
    
    def __init__(self, config: dict):
        """
        Initialize drift metrics with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = AgentLogger.get_logger()
        
        drift_config = config.get('drift_detection', {})
        self.kl_threshold = drift_config.get('kl_divergence_threshold', 0.5)
        self.js_threshold = drift_config.get('jensen_shannon_threshold', 0.3)
        self.wasserstein_threshold = drift_config.get('wasserstein_threshold', 0.5)
        self.n_bins = drift_config.get('histogram_bins', 20)
        
    def kl_divergence(self, reference: np.ndarray, current: np.ndarray) -> float:
        """
        Calculate Kullback-Leibler Divergence between two distributions.
        KL(P || Q) measures how P diverges from Q.
        
        Args:
            reference: Reference distribution (P)
            current: Current distribution (Q)
            
        Returns:
            KL divergence value (0 = identical, higher = more different)
        """
        ref_hist, bin_edges = np.histogram(reference, bins=self.n_bins, density=True)
        cur_hist, _ = np.histogram(current, bins=bin_edges, density=True)
        
        epsilon = 1e-10
        ref_hist = np.clip(ref_hist, epsilon, None)
        cur_hist = np.clip(cur_hist, epsilon, None)
        
        ref_hist = ref_hist / ref_hist.sum()
        cur_hist = cur_hist / cur_hist.sum()
        
        kl_div = entropy(ref_hist, cur_hist)
        
        return float(kl_div)
    
    def jensen_shannon_distance(self, reference: np.ndarray, 
                                current: np.ndarray) -> float:
        """
        Calculate Jensen-Shannon Distance between two distributions.
        Symmetric and bounded metric derived from KL divergence.
        
        Args:
            reference: Reference distribution
            current: Current distribution
            
        Returns:
            JS distance (0 = identical, 1 = completely different)
        """
        ref_hist, bin_edges = np.histogram(reference, bins=self.n_bins, density=True)
        cur_hist, _ = np.histogram(current, bins=bin_edges, density=True)
        
        epsilon = 1e-10
        ref_hist = np.clip(ref_hist, epsilon, None)
        cur_hist = np.clip(cur_hist, epsilon, None)
        
        ref_hist = ref_hist / ref_hist.sum()
        cur_hist = cur_hist / cur_hist.sum()
        
        js_dist = jensenshannon(ref_hist, cur_hist)
        
        return float(js_dist)
    
    def wasserstein_dist(self, reference: np.ndarray, 
                        current: np.ndarray) -> float:
        """
        Calculate Wasserstein Distance (Earth Mover's Distance).
        Measures the minimum "work" to transform one distribution into another.
        
        Args:
            reference: Reference distribution
            current: Current distribution
            
        Returns:
            Wasserstein distance value
        """
        ref_std = np.std(reference)
        if ref_std > 0:
            ref_normalized = (reference - np.mean(reference)) / ref_std
            cur_normalized = (current - np.mean(reference)) / ref_std
        else:
            ref_normalized = reference
            cur_normalized = current
        
        w_dist = wasserstein_distance(ref_normalized, cur_normalized)
        
        return float(w_dist)
    
    def psi(self, reference: np.ndarray, current: np.ndarray, 
           bins: int = 10) -> float:
        """
        Calculate Population Stability Index (PSI).
        Common metric for distribution shift in production ML.
        
        Args:
            reference: Reference distribution
            current: Current distribution
            bins: Number of bins for discretization
            
        Returns:
            PSI value (< 0.1: no shift, 0.1-0.25: moderate, > 0.25: significant)
        """
        ref_hist, bin_edges = np.histogram(reference, bins=bins)
        cur_hist, _ = np.histogram(current, bins=bin_edges)
        
        ref_percents = ref_hist / len(reference)
        cur_percents = cur_hist / len(current)
        
        epsilon = 1e-10
        ref_percents = np.where(ref_percents == 0, epsilon, ref_percents)
        cur_percents = np.where(cur_percents == 0, epsilon, cur_percents)
        
        psi_value = np.sum(
            (cur_percents - ref_percents) * np.log(cur_percents / ref_percents)
        )
        
        return float(psi_value)
    
    def calculate_all_metrics(self, reference: np.ndarray, 
                             current: np.ndarray) -> Dict[str, float]:
        """
        Calculate all drift metrics for a feature.
        
        Args:
            reference: Reference distribution
            current: Current distribution
            
        Returns:
            Dictionary with all metric values
        """
        metrics = {
            'kl_divergence': self.kl_divergence(reference, current),
            'jensen_shannon': self.jensen_shannon_distance(reference, current),
            'wasserstein': self.wasserstein_dist(reference, current),
            'psi': self.psi(reference, current)
        }
        
        return metrics
    
    def check_drift_thresholds(self, metrics: Dict[str, float]) -> Dict[str, bool]:
        """
        Check if metrics exceed their thresholds.
        
        Args:
            metrics: Dictionary of metric values
            
        Returns:
            Dictionary indicating which metrics show drift
        """
        psi_threshold = self.config.get('drift_detection', {}).get('psi_threshold', 0.25)
        
        drift_flags = {
            'kl_divergence': metrics.get('kl_divergence', 0) > self.kl_threshold,
            'jensen_shannon': metrics.get('jensen_shannon', 0) > self.js_threshold,
            'wasserstein': metrics.get('wasserstein', 0) > self.wasserstein_threshold,
            'psi': metrics.get('psi', 0) > psi_threshold
        }
        
        return drift_flags
    
    def calculate_combined_drift_score(self, reference: np.ndarray,
                                       current: np.ndarray) -> Tuple[float, Dict]:
        """
        Calculate a combined drift score from all metrics.
        
        Args:
            reference: Reference distribution
            current: Current distribution
            
        Returns:
            Tuple of (combined_score, detailed_metrics)
        """
        metrics = self.calculate_all_metrics(reference, current)
        drift_flags = self.check_drift_thresholds(metrics)
        
        normalized_kl = min(metrics['kl_divergence'] / self.kl_threshold, 1.0)
        normalized_js = min(metrics['jensen_shannon'] / self.js_threshold, 1.0)
        normalized_ws = min(metrics['wasserstein'] / self.wasserstein_threshold, 1.0)
        psi_threshold = self.config.get('drift_detection', {}).get('psi_threshold', 0.25)
        normalized_psi = min(metrics['psi'] / psi_threshold, 1.0)
        
        combined_score = (normalized_kl + normalized_js + normalized_ws + normalized_psi) / 4.0
        
        detailed = {
            'metrics': metrics,
            'drift_flags': drift_flags,
            'combined_score': combined_score,
            'any_drift': any(drift_flags.values())
        }
        
        return combined_score, detailed


def calculate_feature_drift_metrics(reference_data: np.ndarray,
                                   current_data: np.ndarray,
                                   config: dict = None) -> Dict:
    """
    Convenience function to calculate drift metrics for a feature.
    
    Args:
        reference_data: Reference distribution
        current_data: Current distribution
        config: Configuration dictionary
        
    Returns:
        Dictionary with metrics and drift flags
    """
    if config is None:
        config = {'drift_detection': {}}
    
    metrics = DriftMetrics(config)
    score, details = metrics.calculate_combined_drift_score(reference_data, current_data)
    return details
