"""
SMS Alerts Module
Simulates SMS notifications using console logs (free, no external APIs).
"""

import os
import sys
from typing import Optional, List
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger


class SMSAlertService:
    """
    SMS alert service using console-based mock alerts.
    Simulates SMS functionality without requiring paid services like Twilio.
    """
    
    def __init__(self, config: dict):
        """
        Initialize SMS service with configuration.
        
        Args:
            config: Configuration dictionary containing notification settings
        """
        self.config = config
        self.logger = AgentLogger.get_logger()
        
        notification_config = config.get('notifications', {}).get('sms', {})
        self.enabled = notification_config.get('enabled', True)
        self.phone_numbers = notification_config.get('phone_numbers', [])
        self.alert_history = []
        
    def send_sms_alert(self, message: str, 
                       phone_numbers: Optional[List[str]] = None) -> bool:
        """
        Send an SMS alert (simulated via console).
        
        Args:
            message: SMS message content (max 160 chars recommended)
            phone_numbers: List of phone numbers (optional)
            
        Returns:
            True if alert logged successfully
        """
        if phone_numbers is None:
            phone_numbers = self.phone_numbers if self.phone_numbers else ['+1-XXX-XXX-XXXX (mock)']
        
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        if len(message) > 160:
            self.logger.warning(f"SMS message exceeds 160 chars ({len(message)}), may be truncated")
        
        alert_record = {
            'timestamp': timestamp,
            'message': message,
            'phone_numbers': phone_numbers,
            'status': 'sent (simulated)'
        }
        self.alert_history.append(alert_record)
        
        self._display_sms_alert(message, phone_numbers, timestamp)
        
        self.logger.info(f"SMS alert sent (simulated): {message[:50]}...")
        
        return True
    
    def _display_sms_alert(self, message: str, phone_numbers: List[str], 
                          timestamp: str) -> None:
        """
        Display SMS alert in console format.
        
        Args:
            message: SMS message
            phone_numbers: Target phone numbers
            timestamp: Alert timestamp
        """
        print("\n" + "=" * 60)
        print("📱 SMS ALERT (Simulated)")
        print("=" * 60)
        print(f"Time: {timestamp}")
        print(f"To: {', '.join(phone_numbers)}")
        print("-" * 60)
        print(f"Message ({len(message)} chars):")
        print(message)
        print("=" * 60)
        print("[Status: Delivered (simulated)]")
        print("=" * 60 + "\n")
    
    def send_urgent_sms(self, message: str) -> bool:
        """
        Send an urgent SMS with priority formatting.
        
        Args:
            message: Urgent message content
            
        Returns:
            True if successful
        """
        urgent_message = f"🚨 URGENT: {message}"
        return self.send_sms_alert(urgent_message)
    
    def get_alert_history(self) -> List[dict]:
        """
        Get history of all SMS alerts sent.
        
        Returns:
            List of alert records
        """
        return self.alert_history


def send_sms_alert(message: str, config: dict = None) -> bool:
    """
    Convenience function to send SMS alert.
    
    Args:
        message: SMS message
        config: Configuration dictionary
        
    Returns:
        True if successful
    """
    if config is None:
        config = {}
    
    service = SMSAlertService(config)
    return service.send_sms_alert(message)
