"""
Reporter Agent
Generates reports and summaries of system activities.
Includes webhook notifications to Slack and Discord.
"""

import os
import sys
from typing import Dict, List, Optional
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger
from notifications.webhook_alerts import WebhookAlertService


class ReporterAgent:
    """
    Generates comprehensive reports about drift detection, retraining,
    and deployment activities.
    Sends notifications via Slack and Discord webhooks.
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
        
        self.webhook_service = WebhookAlertService(config)
        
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
        
        self._send_event_webhook(event_type, details)
    
    def _send_event_webhook(self, event_type: str, details: Dict) -> None:
        """
        Send webhook notification for an event.
        
        Args:
            event_type: Type of event
            details: Event details
        """
        emoji_map = {
            'initial_training': '🎓',
            'monitoring_normal': '📊',
            'drift_introduced': '⚠️',
            'drift_detection': '🔍',
            'retraining': '🔄',
            'deployment': '🚀',
            'verification': '✅',
            'error': '❌'
        }
        
        emoji = emoji_map.get(event_type, '📝')
        
        message = f"{emoji} **{event_type.upper()}**\n"
        
        for key, value in details.items():
            if isinstance(value, dict):
                if 'accuracy' in value:
                    message += f"  • Accuracy: {value['accuracy']:.4f}\n"
            elif isinstance(value, (int, float)):
                message += f"  • {key}: {value:.4f}\n" if isinstance(value, float) else f"  • {key}: {value}\n"
            elif isinstance(value, bool):
                message += f"  • {key}: {'Yes' if value else 'No'}\n"
            elif key not in ['ks_statistics', 'feature_metrics']:
                message += f"  • {key}: {value}\n"
        
        self.webhook_service.send_slack_alert(message)
        self.webhook_service.send_discord_alert(message)
    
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
        
        self.webhook_service.send_to_all(
            "📋 **SUMMARY REPORT GENERATED**\n"
            f"Total Events: {len(self.events)}\n"
            f"Event Types: {', '.join(event_types.keys())}"
        )
        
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
            self.webhook_service.send_to_all(f"❌ **ERROR**: {message}")
        elif alert_type == 'WARNING':
            self.logger.warning(message)
            self.webhook_service.send_to_all(f"⚠️ **WARNING**: {message}")
        elif alert_type == 'SUCCESS':
            self.logger.info(message)
            self.webhook_service.send_to_all(f"✅ **SUCCESS**: {message}")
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
            f"Advanced Drift Detected: {drift_results.get('advanced_drift_detected', False)}",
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
                    "DRIFTED FEATURES (KS Test):",
                    f"  Number of features with drift: {details['n_drifted_features']}",
                    f"  Features: {', '.join(details['drifted_features'])}",
                    ""
                ])
        
        if 'advanced_drift_details' in drift_results:
            advanced = drift_results['advanced_drift_details']
            if advanced.get('feature_metrics'):
                report_lines.append("ADVANCED DRIFT METRICS:")
                for feature, metrics in list(advanced['feature_metrics'].items())[:5]:
                    report_lines.append(
                        f"  {feature}: KL={metrics['kl_divergence']:.4f}, "
                        f"JS={metrics['jensen_shannon']:.4f}, "
                        f"WS={metrics['wasserstein']:.4f}, "
                        f"PSI={metrics['psi']:.4f}"
                    )
                report_lines.append("")
        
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
    
    def plot_drift_metrics(self, drift_results: Dict, output_path: str = None) -> None:
        """
        Generate drift metrics visualization.
        
        Args:
            drift_results: Drift detection results with advanced metrics
            output_path: Path to save the plot
        """
        advanced_details = drift_results.get('advanced_drift_details', {})
        feature_metrics = advanced_details.get('feature_metrics', {})
        
        if not feature_metrics:
            self.logger.warning("No advanced drift metrics to plot")
            return
        
        features = list(feature_metrics.keys())[:6]
        
        metrics_names = ['kl_divergence', 'jensen_shannon', 'wasserstein', 'psi']
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for idx, metric_name in enumerate(metrics_names):
            values = [feature_metrics[f][metric_name] for f in features]
            axes[idx].bar(range(len(features)), values, color='steelblue')
            axes[idx].set_xticks(range(len(features)))
            axes[idx].set_xticklabels([f[:15] for f in features], rotation=45, ha='right')
            axes[idx].set_title(metric_name.replace('_', ' ').title(), fontsize=12)
            axes[idx].set_ylabel('Score')
        
        plt.suptitle('Drift Metrics by Feature', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if output_path is None:
            output_path = os.path.join(
                self.config['reporting']['plot_output_path'],
                f"drift_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            )
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Drift metrics plot saved: {output_path}")
    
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
