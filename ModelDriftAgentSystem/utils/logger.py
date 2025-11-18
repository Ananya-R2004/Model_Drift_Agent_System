"""
Centralized Logging Utility
Provides consistent logging across all agents and components.
"""

import logging
import os
from typing import Optional


class AgentLogger:
    """
    Centralized logger for the Model Drift Remediation Agent System.
    Provides file-based logging with timestamps and log levels.
    """
    
    _instance: Optional[logging.Logger] = None
    _initialized: bool = False
    
    @classmethod
    def get_logger(cls, name: str = "AgentSystem", 
                   log_file: str = "logs/app.log",
                   log_level: str = "INFO") -> logging.Logger:
        """
        Get or create the centralized logger instance.
        
        Args:
            name: Logger name
            log_file: Path to log file
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            
        Returns:
            Configured logger instance
        """
        if cls._instance is None or not cls._initialized:
            cls._instance = cls._setup_logger(name, log_file, log_level)
            cls._initialized = True
        
        return cls._instance
    
    @staticmethod
    def _setup_logger(name: str, log_file: str, log_level: str) -> logging.Logger:
        """
        Set up and configure the logger.
        
        Args:
            name: Logger name
            log_file: Path to log file
            log_level: Logging level
            
        Returns:
            Configured logger
        """
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, log_level.upper()))
        
        logger.handlers.clear()
        
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(getattr(logging, log_level.upper()))
        
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, log_level.upper()))
        
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    @classmethod
    def reset_logger(cls) -> None:
        """Reset the logger instance (useful for testing)."""
        if cls._instance:
            handlers = cls._instance.handlers[:]
            for handler in handlers:
                handler.close()
                cls._instance.removeHandler(handler)
        cls._instance = None
        cls._initialized = False
