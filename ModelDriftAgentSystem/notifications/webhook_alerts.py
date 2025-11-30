"""
Webhook Alerts Module
Sends notifications to Slack and Discord via free webhooks.
"""

import json
import urllib.request
import urllib.error
import os
import sys
from typing import Optional, Dict, Any
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger


class WebhookAlertService:
    """
    Webhook alert service for Slack and Discord integrations.
    Uses free webhook URLs for notifications.
    """
    
    def __init__(self, config: dict):
        """
        Initialize webhook service with configuration.
        
        Args:
            config: Configuration dictionary containing webhook settings
        """
        self.config = config
        self.logger = AgentLogger.get_logger()
        
        webhook_config = config.get('notifications', {}).get('webhooks', {})
        self.slack_webhook_url = webhook_config.get('slack_url', '')
        self.discord_webhook_url = webhook_config.get('discord_url', '')
        self.slack_enabled = webhook_config.get('slack_enabled', False)
        self.discord_enabled = webhook_config.get('discord_enabled', False)
        
    def send_slack_alert(self, message: str, channel: Optional[str] = None,
                        username: str = "MLOps Bot") -> bool:
        """
        Send alert to Slack via webhook.
        
        Args:
            message: Alert message
            channel: Slack channel (optional, uses webhook default)
            username: Bot username
            
        Returns:
            True if successful, False otherwise
        """
        if not self.slack_enabled or not self.slack_webhook_url:
            self.logger.info(f"[SLACK ALERT - DISABLED] {message}")
            self._log_mock_slack(message, username)
            return True
        
        payload = {
            "text": message,
            "username": username,
            "icon_emoji": ":robot_face:",
            "attachments": [
                {
                    "color": "#36a64f",
                    "footer": f"MLOps Agent System | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                }
            ]
        }
        
        if channel:
            payload["channel"] = channel
        
        return self._send_webhook(self.slack_webhook_url, payload, "Slack")
    
    def send_discord_alert(self, message: str, 
                          username: str = "MLOps Bot") -> bool:
        """
        Send alert to Discord via webhook.
        
        Args:
            message: Alert message
            username: Bot username
            
        Returns:
            True if successful, False otherwise
        """
        if not self.discord_enabled or not self.discord_webhook_url:
            self.logger.info(f"[DISCORD ALERT - DISABLED] {message}")
            self._log_mock_discord(message, username)
            return True
        
        payload = {
            "content": message,
            "username": username,
            "embeds": [
                {
                    "title": "MLOps Alert",
                    "description": message,
                    "color": 3066993,
                    "footer": {
                        "text": f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                    }
                }
            ]
        }
        
        return self._send_webhook(self.discord_webhook_url, payload, "Discord")
    
    def _send_webhook(self, url: str, payload: Dict[str, Any], 
                     platform: str) -> bool:
        """
        Send webhook request.
        
        Args:
            url: Webhook URL
            payload: JSON payload
            platform: Platform name for logging
            
        Returns:
            True if successful
        """
        try:
            data = json.dumps(payload).encode('utf-8')
            
            req = urllib.request.Request(
                url,
                data=data,
                headers={'Content-Type': 'application/json'}
            )
            
            with urllib.request.urlopen(req, timeout=10) as response:
                if response.status in [200, 204]:
                    self.logger.info(f"{platform} alert sent successfully")
                    return True
                else:
                    self.logger.warning(f"{platform} webhook returned status {response.status}")
                    return False
                    
        except urllib.error.URLError as e:
            self.logger.error(f"Failed to send {platform} webhook: {e}")
            return False
        except Exception as e:
            self.logger.error(f"{platform} webhook error: {e}")
            return False
    
    def _log_mock_slack(self, message: str, username: str) -> None:
        """Log mock Slack alert to console."""
        print("\n" + "=" * 60)
        print("💬 SLACK ALERT (Mock/Disabled)")
        print("=" * 60)
        print(f"Bot: {username}")
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("-" * 60)
        print(message)
        print("=" * 60 + "\n")
    
    def _log_mock_discord(self, message: str, username: str) -> None:
        """Log mock Discord alert to console."""
        print("\n" + "=" * 60)
        print("🎮 DISCORD ALERT (Mock/Disabled)")
        print("=" * 60)
        print(f"Bot: {username}")
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("-" * 60)
        print(message)
        print("=" * 60 + "\n")
    
    def send_to_all(self, message: str) -> Dict[str, bool]:
        """
        Send alert to all configured platforms.
        
        Args:
            message: Alert message
            
        Returns:
            Dictionary of platform: success status
        """
        results = {}
        results['slack'] = self.send_slack_alert(message)
        results['discord'] = self.send_discord_alert(message)
        return results


def send_slack_alert(message: str, config: dict = None) -> bool:
    """
    Convenience function to send Slack alert.
    
    Args:
        message: Alert message
        config: Configuration dictionary
        
    Returns:
        True if successful
    """
    if config is None:
        config = {}
    
    service = WebhookAlertService(config)
    return service.send_slack_alert(message)


def send_discord_alert(message: str, config: dict = None) -> bool:
    """
    Convenience function to send Discord alert.
    
    Args:
        message: Alert message
        config: Configuration dictionary
        
    Returns:
        True if successful
    """
    if config is None:
        config = {}
    
    service = WebhookAlertService(config)
    return service.send_discord_alert(message)
