"""
Main Orchestrator for Model Drift Remediation Agent System
Simulates the complete lifecycle: train -> monitor -> detect drift -> retrain -> redeploy
"""

import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.config_loader import load_config
from utils.logger import AgentLogger
from utils.load_data import load_sklearn_dataset, introduce_drift
from pipeline.preprocess import DataPreprocessor
from pipeline.train import ModelTrainer
from pipeline.evaluate import ModelEvaluator
from agents.monitoring_agent import MonitoringAgent
from agents.drift_detection_agent import DriftDetectionAgent
from agents.retraining_agent import RetrainingAgent
from agents.deployment_agent import DeploymentAgent
from agents.reporter_agent import ReporterAgent


class ModelDriftRemediationSystem:
    """
    Orchestrates the complete multi-agent system for model drift remediation.
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize the system with configuration.
        
        Args:
            config_path: Path to configuration file
        """
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
        
        self.config = load_config(config_path)
        self.logger = AgentLogger.get_logger(
            log_file=self.config['logging']['log_file'],
            log_level=self.config['logging']['log_level']
        )
        
        self.preprocessor = DataPreprocessor(self.config)
        self.trainer = ModelTrainer(self.config)
        self.evaluator = ModelEvaluator(self.config)
        self.monitoring_agent = MonitoringAgent(self.config)
        self.drift_agent = DriftDetectionAgent(self.config)
        self.retraining_agent = RetrainingAgent(self.config)
        self.deployment_agent = DeploymentAgent(self.config)
        self.reporter = ReporterAgent(self.config)
        
        self.baseline_metrics = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def run_complete_lifecycle(self) -> None:
        """
        Execute the complete MLOps lifecycle simulation.
        """
        self.logger.info("\n\n" + "=" * 80)
        self.logger.info("MODEL DRIFT REMEDIATION AGENT SYSTEM - STARTING")
        self.logger.info("=" * 80 + "\n")
        
        self.reporter.print_alert("INFO", "System initialization complete")
        
        self._phase_1_initial_training()
        
        self._phase_2_monitoring_normal()
        
        self._phase_3_introduce_drift()
        
        self._phase_4_detect_drift()
        
        self._phase_5_retrain_model()
        
        self._phase_6_deploy_new_model()
        
        self._phase_7_verify_remediation()
        
        self._phase_8_generate_report()
        
        self.reporter.print_alert("SUCCESS", "SYSTEM LIFECYCLE COMPLETED SUCCESSFULLY")
    
    def _phase_1_initial_training(self) -> None:
        """Phase 1: Train baseline model."""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PHASE 1: INITIAL MODEL TRAINING")
        self.logger.info("=" * 80)
        
        self.reporter.print_alert("INFO", "Phase 1: Training baseline model")
        
        self.X_train, self.X_test, self.y_train, self.y_test = \
            self.preprocessor.load_and_preprocess()
        
        train_metrics = self.trainer.train_model(self.X_train, self.y_train)
        
        self.baseline_metrics = self.evaluator.evaluate_model(
            self.trainer.get_model(), self.X_test, self.y_test
        )
        
        self.trainer.save_model()
        
        self.monitoring_agent.set_baseline_accuracy(self.baseline_metrics['accuracy'])
        
        self.reporter.log_event("initial_training", {
            "train_metrics": train_metrics,
            "baseline_metrics": self.baseline_metrics
        })
        
        self.reporter.print_alert(
            "SUCCESS",
            f"Baseline model trained - Accuracy: {self.baseline_metrics['accuracy']:.4f}"
        )
    
    def _phase_2_monitoring_normal(self) -> None:
        """Phase 2: Monitor model with normal data."""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PHASE 2: MONITORING WITH NORMAL DATA")
        self.logger.info("=" * 80)
        
        self.reporter.print_alert("INFO", "Phase 2: Monitoring model performance")
        
        self.monitoring_agent.load_model()
        
        self.drift_agent.set_reference_data(self.X_train)
        
        sample_size = 30
        X_sample = self.X_test.iloc[:sample_size]
        y_sample = self.y_test.iloc[:sample_size]
        
        current_metrics = self.monitoring_agent.monitor_performance(X_sample, y_sample)
        
        degradation_detected = self.monitoring_agent.check_performance_degradation(
            current_metrics
        )
        
        self.reporter.log_event("monitoring_normal", {
            "metrics": current_metrics,
            "degradation_detected": degradation_detected
        })
        
        self.reporter.print_alert(
            "SUCCESS",
            f"Normal monitoring complete - Accuracy: {current_metrics['accuracy']:.4f}"
        )
    
    def _phase_3_introduce_drift(self) -> None:
        """Phase 3: Introduce synthetic drift."""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PHASE 3: INTRODUCING SYNTHETIC DRIFT")
        self.logger.info("=" * 80)
        
        self.reporter.print_alert("WARNING", "Phase 3: Introducing data drift for simulation")
        
        self.X_test_drifted = introduce_drift(
            self.X_test,
            drift_type="shift",
            magnitude=2.5,
            feature_indices=[0, 1]
        )
        
        self.reporter.log_event("drift_introduced", {
            "drift_type": "shift",
            "magnitude": 2.5,
            "affected_features": [0, 1]
        })
        
        self.logger.info("Synthetic drift introduced to test data")
    
    def _phase_4_detect_drift(self) -> None:
        """Phase 4: Detect drift."""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PHASE 4: DRIFT DETECTION")
        self.logger.info("=" * 80)
        
        self.reporter.print_alert("INFO", "Phase 4: Running drift detection")
        
        sample_size = 40
        X_drifted_sample = self.X_test_drifted.iloc[:sample_size]
        y_drifted_sample = self.y_test.iloc[:sample_size]
        
        current_metrics = self.monitoring_agent.monitor_performance(
            X_drifted_sample, y_drifted_sample
        )
        
        drift_results = self.drift_agent.detect_drift(
            X_drifted_sample,
            self.baseline_metrics['accuracy'],
            current_metrics['accuracy']
        )
        
        drift_report = self.reporter.generate_drift_report(drift_results)
        print(drift_report)
        
        self.reporter.log_event("drift_detection", drift_results)
        
        if drift_results['overall_drift_detected']:
            self.reporter.print_alert(
                "WARNING",
                f"DRIFT DETECTED - Accuracy dropped from {self.baseline_metrics['accuracy']:.4f} "
                f"to {current_metrics['accuracy']:.4f}"
            )
        else:
            self.reporter.print_alert("INFO", "No drift detected")
    
    def _phase_5_retrain_model(self) -> None:
        """Phase 5: Retrain model."""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PHASE 5: MODEL RETRAINING")
        self.logger.info("=" * 80)
        
        self.reporter.print_alert("INFO", "Phase 5: Retraining model due to drift")
        
        retraining_results = self.retraining_agent.retrain_model()
        
        self.reporter.log_event("retraining", retraining_results)
        
        self.reporter.print_alert(
            "SUCCESS",
            f"Model retrained - Version: {retraining_results['version']}, "
            f"Accuracy: {retraining_results['test_metrics']['accuracy']:.4f}"
        )
    
    def _phase_6_deploy_new_model(self) -> None:
        """Phase 6: Deploy new model."""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PHASE 6: MODEL DEPLOYMENT")
        self.logger.info("=" * 80)
        
        self.reporter.print_alert("INFO", "Phase 6: Deploying retrained model")
        
        new_model_path = f"model/model_v{self.retraining_agent.get_current_version()}.pkl"
        
        deployment_info = self.deployment_agent.deploy_model(
            new_model_path, create_backup=True
        )
        
        verified = self.deployment_agent.verify_deployment(
            deployment_info['deployed_path']
        )
        
        self.reporter.log_event("deployment", {
            **deployment_info,
            "verified": verified
        })
        
        if verified:
            self.reporter.print_alert("SUCCESS", "New model deployed and verified")
        else:
            self.reporter.print_alert("ERROR", "Deployment verification failed")
    
    def _phase_7_verify_remediation(self) -> None:
        """Phase 7: Verify that drift is remediated."""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PHASE 7: VERIFICATION")
        self.logger.info("=" * 80)
        
        self.reporter.print_alert("INFO", "Phase 7: Verifying drift remediation")
        
        self.monitoring_agent.load_model()
        
        sample_size = 40
        X_verify = self.X_test_drifted.iloc[:sample_size]
        y_verify = self.y_test.iloc[:sample_size]
        
        post_retrain_metrics = self.monitoring_agent.monitor_performance(
            X_verify, y_verify
        )
        
        self.reporter.log_event("verification", {
            "post_retrain_metrics": post_retrain_metrics
        })
        
        self.reporter.print_alert(
            "SUCCESS",
            f"Verification complete - New accuracy: {post_retrain_metrics['accuracy']:.4f}"
        )
    
    def _phase_8_generate_report(self) -> None:
        """Phase 8: Generate final report."""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PHASE 8: FINAL REPORTING")
        self.logger.info("=" * 80)
        
        self.reporter.print_alert("INFO", "Phase 8: Generating final report")
        
        performance_history = self.monitoring_agent.get_performance_history()
        
        if self.config['reporting']['enable_plots']:
            self.reporter.plot_performance_history(performance_history)
        
        final_report = self.reporter.generate_summary_report()
        
        print(final_report)
        
        report_path = self.reporter.save_report(final_report)
        
        self.logger.info(f"Final report saved to: {report_path}")


def main():
    """Main entry point."""
    print("\n" + "=" * 80)
    print("MODEL DRIFT REMEDIATION AGENT SYSTEM")
    print("Multi-Agent MLOps Automation")
    print("=" * 80 + "\n")
    
    system = ModelDriftRemediationSystem()
    
    try:
        system.run_complete_lifecycle()
    except Exception as e:
        system.logger.error(f"System error: {str(e)}", exc_info=True)
        system.reporter.print_alert("ERROR", f"System failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
