"""
Data Preprocessing Pipeline
Handles data loading, cleaning, scaling, and train-test split.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.load_data import load_sklearn_dataset
from utils.logger import AgentLogger


class DataPreprocessor:
    """
    Handles all data preprocessing tasks including loading, cleaning,
    scaling, and splitting data.
    """
    
    def __init__(self, config: dict):
        """
        Initialize the preprocessor with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = AgentLogger.get_logger()
        self.scaler = StandardScaler()
        
    def load_and_preprocess(self, dataset_name: Optional[str] = None) -> Tuple[
        pd.DataFrame, pd.DataFrame, pd.Series, pd.Series
    ]:
        """
        Load and preprocess the dataset.
        
        Args:
            dataset_name: Name of the dataset to load (overrides config)
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        if dataset_name is None:
            dataset_name = self.config['data']['dataset_name']
        
        self.logger.info(f"Loading dataset: {dataset_name}")
        X, y = load_sklearn_dataset(dataset_name)
        
        self.logger.info(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
        
        X_clean = self._clean_data(X)
        
        X_train, X_test, y_train, y_test = self._split_data(X_clean, y)
        
        X_train_scaled = self._scale_data(X_train, fit=True)
        X_test_scaled = self._scale_data(X_test, fit=False)
        
        self.logger.info(f"Data preprocessing complete: "
                        f"Train={X_train_scaled.shape}, Test={X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def _clean_data(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the data (handle missing values, outliers, etc.).
        
        Args:
            X: Input features
            
        Returns:
            Cleaned features
        """
        X_clean = X.copy()
        
        missing_count = X_clean.isnull().sum().sum()
        if missing_count > 0:
            self.logger.warning(f"Found {missing_count} missing values, filling with median")
            X_clean = X_clean.fillna(X_clean.median())
        
        return X_clean
    
    def _split_data(self, X: pd.DataFrame, y: pd.Series) -> Tuple[
        pd.DataFrame, pd.DataFrame, pd.Series, pd.Series
    ]:
        """
        Split data into train and test sets.
        
        Args:
            X: Features
            y: Target
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        test_size = self.config['data']['train_test_split']
        random_state = self.config['data']['random_seed']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        self.logger.info(f"Data split: {len(X_train)} train, {len(X_test)} test samples")
        
        return X_train, X_test, y_train, y_test
    
    def _scale_data(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Scale features using StandardScaler.
        
        Args:
            X: Features to scale
            fit: Whether to fit the scaler (True for train, False for test)
            
        Returns:
            Scaled features
        """
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            self.logger.info("Fitted and transformed features with StandardScaler")
        else:
            X_scaled = self.scaler.transform(X)
            self.logger.info("Transformed features with fitted StandardScaler")
        
        return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    def transform_new_data(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using the fitted scaler.
        
        Args:
            X: New data to transform
            
        Returns:
            Scaled features
        """
        X_clean = self._clean_data(X)
        X_scaled = self.scaler.transform(X_clean)
        return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
