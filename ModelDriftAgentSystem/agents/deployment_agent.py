"""
Deployment Agent
Manages model deployment and version management.
Sends notifications on deployment events.
"""

import shutil
import os
import sys
from datetime import datetime
from typing import Dict, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger
from notifications.email_alerts import EmailAlertService
from notifications.sms_alerts import SMSAlertService


class DeploymentAgent:
    """
    Handles model deployment, rollback, and version management.
    Sends notifications on deployment events.
    """
    
    def __init__(self, config: dict):
        """
        Initialize the deployment agent.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = AgentLogger.get_logger()
        self.deployed_version = None
        self.deployment_history = []
        
        self.email_service = EmailAlertService(config)
        self.sms_service = SMSAlertService(config)
        
    def deploy_model(self, model_path: str, create_backup: bool = True) -> Dict:
        """
        Deploy a new model version to production.
        
        Args:
            model_path: Path to the model file to deploy
            create_backup: Whether to backup current model
            
        Returns:
            Dictionary containing deployment details
        """
        if not os.path.exists(model_path):
            self._send_error_alert(f"Deployment failed: Model not found at {model_path}")
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        production_path = self.config['model']['path']
        
        if create_backup and os.path.exists(production_path):
            self._backup_current_model(production_path)
        
        shutil.copy2(model_path, production_path)
        
        deployment_info = {
            'source_path': model_path,
            'deployed_path': production_path,
            'timestamp': datetime.now().isoformat(),
            'backup_created': create_backup
        }
        
        self.deployment_history.append(deployment_info)
        
        self.logger.info("=" * 60)
        self.logger.info("MODEL DEPLOYMENT SUCCESSFUL")
        self.logger.info(f"Source: {model_path}")
        self.logger.info(f"Deployed to: {production_path}")
        self.logger.info(f"Timestamp: {deployment_info['timestamp']}")
        self.logger.info("=" * 60)
        
        self._send_deployment_alert(deployment_info)
        
        return deployment_info
    
    def _send_deployment_alert(self, deployment_info: Dict) -> None:
        """
        Send alert when model is deployed.
        
        Args:
            deployment_info: Deployment details
        """
        alerts_config = self.config.get('notifications', {}).get('alerts', {})
        
        if not alerts_config.get('on_deployment', True):
            return
        
        message = (
            f"New model deployed successfully!\n\n"
            f"Source: {deployment_info['source_path']}\n"
            f"Deployed To: {deployment_info['deployed_path']}\n"
            f"Backup Created: {deployment_info['backup_created']}\n"
            f"Timestamp: {deployment_info['timestamp']}"
        )
        
        self.email_service.send_email_alert(
            subject="Model Deployed Successfully",
            message=message
        )
        
        self.sms_service.send_sms_alert(
            "MLOps: New model deployed successfully to production!"
        )
    
    def _send_error_alert(self, error_message: str) -> None:
        """
        Send alert on deployment error.
        
        Args:
            error_message: Error details
        """
        alerts_config = self.config.get('notifications', {}).get('alerts', {})
        
        if not alerts_config.get('on_error', True):
            return
        
        self.email_service.send_email_alert(
            subject="Deployment Error",
            message=f"Deployment failed with error:\n\n{error_message}"
        )
        
        self.sms_service.send_urgent_sms(f"MLOps Error: {error_message[:100]}")
    
    def _backup_current_model(self, model_path: str) -> str:
        """
        Create backup of current production model.
        
        Args:
            model_path: Path to current production model
            
        Returns:
            Path to backup file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = os.path.join(os.path.dirname(model_path), "backups")
        os.makedirs(backup_dir, exist_ok=True)
        
        backup_path = os.path.join(backup_dir, f"model_backup_{timestamp}.pkl")
        shutil.copy2(model_path, backup_path)
        
        self.logger.info(f"Backup created: {backup_path}")
        
        return backup_path
    
    def rollback_model(self, version: int = None) -> Dict:
        """
        Rollback to a previous model version.
        
        Args:
            version: Version number to rollback to (latest backup if None)
            
        Returns:
            Dictionary containing rollback details
        """
        self.logger.warning("Initiating model rollback...")
        
        backup_dir = os.path.join(os.path.dirname(self.config['model']['path']), "backups")
        
        if not os.path.exists(backup_dir):
            self._send_error_alert("Rollback failed: No backups found")
            raise FileNotFoundError("No backups found for rollback")
        
        backup_files = sorted([
            f for f in os.listdir(backup_dir) if f.endswith('.pkl')
        ], reverse=True)
        
        if not backup_files:
            self._send_error_alert("Rollback failed: No backup files available")
            raise FileNotFoundError("No backup files available")
        
        backup_path = os.path.join(backup_dir, backup_files[0])
        
        production_path = self.config['model']['path']
        shutil.copy2(backup_path, production_path)
        
        rollback_info = {
            'backup_restored': backup_path,
            'deployed_path': production_path,
            'timestamp': datetime.now().isoformat()
        }
        
        self.logger.warning(f"Model rolled back from: {backup_path}")
        
        self.sms_service.send_urgent_sms("MLOps: Model rollback executed!")
        self.email_service.send_email_alert(
            subject="Model Rollback Executed",
            message=f"Model was rolled back from backup:\n{backup_path}"
        )
        
        return rollback_info
    
    def get_deployment_history(self) -> list:
        """
        Get the deployment history.
        
        Returns:
            List of deployment records
        """
        return self.deployment_history
    
    def verify_deployment(self, model_path: str) -> bool:
        """
        Verify that a model is properly deployed.
        
        Args:
            model_path: Path to verify
            
        Returns:
            True if model exists and is valid
        """
        if not os.path.exists(model_path):
            self.logger.error(f"Deployment verification failed: {model_path} not found")
            return False
        
        file_size = os.path.getsize(model_path)
        if file_size == 0:
            self.logger.error(f"Deployment verification failed: {model_path} is empty")
            return False
        
        self.logger.info(f"Deployment verified: {model_path} ({file_size} bytes)")
        return True
