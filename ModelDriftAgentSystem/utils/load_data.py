"""
Data Loading Utility
Provides functions to load datasets from sklearn or other sources.
"""

import numpy as np
import pandas as pd
from sklearn import datasets
from typing import Tuple, Optional
import os


def load_sklearn_dataset(dataset_name: str = "iris") -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load a built-in sklearn dataset.
    
    Args:
        dataset_name: Name of the sklearn dataset (iris, wine, breast_cancer, digits)
        
    Returns:
        Tuple of (features DataFrame, target Series)
        
    Raises:
        ValueError: If dataset name is not supported
    """
    dataset_loaders = {
        'iris': datasets.load_iris,
        'wine': datasets.load_wine,
        'breast_cancer': datasets.load_breast_cancer,
        'digits': datasets.load_digits
    }
    
    if dataset_name not in dataset_loaders:
        raise ValueError(f"Dataset '{dataset_name}' not supported. "
                        f"Choose from: {list(dataset_loaders.keys())}")
    
    data = dataset_loaders[dataset_name]()
    
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')
    
    return X, y


def load_csv_dataset(file_path: str, target_column: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load dataset from CSV file.
    
    Args:
        file_path: Path to CSV file
        target_column: Name of the target column
        
    Returns:
        Tuple of (features DataFrame, target Series)
        
    Raises:
        FileNotFoundError: If file doesn't exist
        KeyError: If target column not found
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    df = pd.read_csv(file_path)
    
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in dataset")
    
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    return X, y


def save_dataset(X: pd.DataFrame, y: pd.Series, output_path: str) -> None:
    """
    Save dataset to CSV file.
    
    Args:
        X: Features DataFrame
        y: Target Series
        output_path: Path to save the CSV file
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df = X.copy()
    df['target'] = y
    df.to_csv(output_path, index=False)


def introduce_drift(X: pd.DataFrame, drift_type: str = "shift", 
                   magnitude: float = 2.0, feature_indices: Optional[list] = None) -> pd.DataFrame:
    """
    Introduce synthetic drift into the dataset for testing.
    
    Args:
        X: Original features DataFrame
        drift_type: Type of drift ('shift', 'scale', 'noise')
        magnitude: Magnitude of drift
        feature_indices: Which features to apply drift to (None = all)
        
    Returns:
        DataFrame with drift introduced
    """
    X_drifted = X.copy()
    
    if feature_indices is None:
        feature_indices = list(range(len(X.columns)))
    
    for idx in feature_indices:
        col = X.columns[idx]
        
        if drift_type == "shift":
            X_drifted[col] = X_drifted[col] + magnitude * X_drifted[col].std()
        elif drift_type == "scale":
            X_drifted[col] = X_drifted[col] * magnitude
        elif drift_type == "noise":
            noise = np.random.normal(0, magnitude * X_drifted[col].std(), size=len(X_drifted))
            X_drifted[col] = X_drifted[col] + noise
    
    return X_drifted
