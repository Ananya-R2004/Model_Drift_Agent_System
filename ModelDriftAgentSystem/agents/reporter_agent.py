"""
Reporter Agent
Generates reports and summaries of system activities.
"""

import os
import sys
from typing import Dict, List, Optional
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger


class ReporterAgent:
    """
    Generates comprehensive reports about drift detection, retraining,
    and deployment activities.
    """
    
    def __init__(self, config: dict):
        """
        Initialize the reporter agent.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = AgentLogger.get_logger()
        self.events = []
        
    def log_event(self, event_type: str, details: Dict) -> None:
        """
        Log an event for reporting.
        
        Args:
            event_type: Type of event (drift, retraining, deployment, etc.)
            details: Event details
        """
        event = {
            'type': event_type,
            'timestamp': datetime.now().isoformat(),
            'details': details
        }
        self.events.append(event)
    
    def generate_summary_report(self) -> str:
        """
        Generate a summary report of all events.
        
        Returns:
            Formatted report string
        """
        report_lines = [
            "\n" + "=" * 80,
            "MODEL DRIFT REMEDIATION SYSTEM - SUMMARY REPORT",
            "=" * 80,
            f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Total Events: {len(self.events)}",
            "=" * 80,
            ""
        ]
        
        event_types = {}
        for event in self.events:
            event_type = event['type']
            event_types[event_type] = event_types.get(event_type, 0) + 1
        
        report_lines.append("EVENT SUMMARY:")
        for event_type, count in event_types.items():
            report_lines.append(f"  - {event_type}: {count}")
        
        report_lines.extend(["", "DETAILED EVENT LOG:", "-" * 80])
        
        for i, event in enumerate(self.events, 1):
            report_lines.append(f"\n{i}. {event['type'].upper()}")
            report_lines.append(f"   Time: {event['timestamp']}")
            
            for key, value in event['details'].items():
                if isinstance(value, dict):
                    report_lines.append(f"   {key}:")
                    for sub_key, sub_value in value.items():
                        report_lines.append(f"      - {sub_key}: {sub_value}")
                else:
                    report_lines.append(f"   {key}: {value}")
        
        report_lines.extend(["", "=" * 80, "END OF REPORT", "=" * 80])
        
        report = "\n".join(report_lines)
        
        self.logger.info("Summary report generated")
        
        return report
    
    def print_alert(self, alert_type: str, message: str) -> None:
        """
        Print a formatted alert message.
        
        Args:
            alert_type: Type of alert (INFO, WARNING, ERROR)
            message: Alert message
        """
        alert_symbols = {
            'INFO': 'ℹ️',
            'WARNING': '⚠️',
            'ERROR': '❌',
            'SUCCESS': '✅'
        }
        
        symbol = alert_symbols.get(alert_type, '•')
        
        alert_lines = [
            "",
            "=" * 80,
            f"{symbol} {alert_type}: {message}",
            "=" * 80,
            ""
        ]
        
        alert = "\n".join(alert_lines)
        print(alert)
        
        if alert_type == 'ERROR':
            self.logger.error(message)
        elif alert_type == 'WARNING':
            self.logger.warning(message)
        else:
            self.logger.info(message)
    
    def generate_drift_report(self, drift_results: Dict) -> str:
        """
        Generate detailed drift detection report.
        
        Args:
            drift_results: Drift detection results
            
        Returns:
            Formatted drift report
        """
        report_lines = [
            "\n" + "=" * 80,
            "DRIFT DETECTION REPORT",
            "=" * 80,
            f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            f"Overall Drift Detected: {drift_results.get('overall_drift_detected', False)}",
            f"Data Drift Detected: {drift_results.get('data_drift_detected', False)}",
            f"Performance Drift Detected: {drift_results.get('performance_drift_detected', False)}",
            ""
        ]
        
        if 'baseline_accuracy' in drift_results:
            report_lines.extend([
                "PERFORMANCE METRICS:",
                f"  Baseline Accuracy: {drift_results['baseline_accuracy']:.4f}",
                f"  Current Accuracy: {drift_results['current_accuracy']:.4f}",
                f"  Degradation: {drift_results['accuracy_degradation']:.4f}",
                ""
            ])
        
        if 'data_drift_details' in drift_results:
            details = drift_results['data_drift_details']
            if details.get('drifted_features'):
                report_lines.extend([
                    "DRIFTED FEATURES:",
                    f"  Number of features with drift: {details['n_drifted_features']}",
                    f"  Features: {', '.join(details['drifted_features'])}",
                    ""
                ])
        
        report_lines.append("=" * 80)
        
        return "\n".join(report_lines)
    
    def plot_performance_history(self, performance_history: List[Dict],
                                 output_path: str = None) -> None:
        """
        Generate performance history plot.
        
        Args:
            performance_history: List of performance metrics over time
            output_path: Path to save the plot
        """
        if not performance_history:
            self.logger.warning("No performance history to plot")
            return
        
        accuracies = [p['accuracy'] for p in performance_history]
        
        plt.figure(figsize=(10, 6))
        plt.plot(accuracies, marker='o', linewidth=2, markersize=6)
        plt.title('Model Performance Over Time', fontsize=14, fontweight='bold')
        plt.xlabel('Evaluation Number', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if output_path is None:
            output_path = os.path.join(
                self.config['reporting']['plot_output_path'],
                f"performance_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            )
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Performance plot saved: {output_path}")
    
    def save_report(self, report: str, filename: str = None) -> str:
        """
        Save report to file.
        
        Args:
            report: Report content
            filename: Output filename
            
        Returns:
            Path to saved report
        """
        if filename is None:
            filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        output_path = os.path.join(self.config['logging']['log_file'].replace('app.log', ''), filename)
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            f.write(report)
        
        self.logger.info(f"Report saved: {output_path}")
        
        return output_path
