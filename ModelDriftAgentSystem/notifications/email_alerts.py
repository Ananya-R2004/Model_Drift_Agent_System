"""
Email Alerts Module
Sends email notifications using smtplib (free, local).
"""

import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import os
import sys
from typing import Optional, List
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import AgentLogger


class EmailAlertService:
    """
    Email alert service using smtplib.
    Supports SMTP servers like Gmail, Outlook, or custom SMTP.
    """
    
    def __init__(self, config: dict):
        """
        Initialize email service with configuration.
        
        Args:
            config: Configuration dictionary containing notification settings
        """
        self.config = config
        self.logger = AgentLogger.get_logger()
        
        notification_config = config.get('notifications', {}).get('email', {})
        self.enabled = notification_config.get('enabled', False)
        self.smtp_server = notification_config.get('smtp_server', 'smtp.gmail.com')
        self.smtp_port = notification_config.get('smtp_port', 587)
        self.sender_email = notification_config.get('sender_email', '')
        self.sender_password = notification_config.get('sender_password', '')
        self.recipients = notification_config.get('recipients', [])
        
    def send_email_alert(self, subject: str, message: str, 
                        recipients: Optional[List[str]] = None) -> bool:
        """
        Send an email alert.
        
        Args:
            subject: Email subject
            message: Email body message
            recipients: List of recipient email addresses (optional, uses config if not provided)
            
        Returns:
            True if email sent successfully, False otherwise
        """
        if not self.enabled:
            self.logger.info(f"[EMAIL ALERT - DISABLED] Subject: {subject}")
            self.logger.info(f"[EMAIL ALERT - DISABLED] Message: {message}")
            self._log_mock_email(subject, message)
            return True
        
        if recipients is None:
            recipients = self.recipients
        
        if not recipients:
            self.logger.warning("No email recipients configured")
            return False
        
        if not self.sender_email or not self.sender_password:
            self.logger.warning("Email credentials not configured, logging alert instead")
            self._log_mock_email(subject, message)
            return True
        
        try:
            msg = MIMEMultipart()
            msg['From'] = self.sender_email
            msg['To'] = ', '.join(recipients)
            msg['Subject'] = f"[MLOps Alert] {subject}"
            
            body = f"""
Model Drift Remediation Agent System - Alert

{message}

---
Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
This is an automated alert from your MLOps system.
            """
            
            msg.attach(MIMEText(body, 'plain'))
            
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.sender_email, self.sender_password)
                server.send_message(msg)
            
            self.logger.info(f"Email alert sent: {subject}")
            return True
            
        except smtplib.SMTPException as e:
            self.logger.error(f"Failed to send email alert: {e}")
            self._log_mock_email(subject, message)
            return False
        except Exception as e:
            self.logger.error(f"Email alert error: {e}")
            self._log_mock_email(subject, message)
            return False
    
    def _log_mock_email(self, subject: str, message: str) -> None:
        """
        Log email alert to console when email is disabled or fails.
        
        Args:
            subject: Email subject
            message: Email message
        """
        print("\n" + "=" * 70)
        print("📧 EMAIL ALERT (Mock/Logged)")
        print("=" * 70)
        print(f"To: {', '.join(self.recipients) if self.recipients else 'Not configured'}")
        print(f"Subject: [MLOps Alert] {subject}")
        print("-" * 70)
        print(message)
        print("=" * 70 + "\n")


def send_email_alert(subject: str, message: str, config: dict = None) -> bool:
    """
    Convenience function to send email alert.
    
    Args:
        subject: Email subject
        message: Email body
        config: Configuration dictionary
        
    Returns:
        True if successful
    """
    if config is None:
        config = {}
    
    service = EmailAlertService(config)
    return service.send_email_alert(subject, message)
