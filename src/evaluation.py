"""
Model evaluation metrics
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


def calculate_rmse(actual, predicted):
    """
    Calculate Root Mean Squared Error
    
    Args:
        actual: True ratings
        predicted: Predicted ratings
        
    Returns:
        RMSE value
    """
    # Remove NaN values
    mask = ~np.isnan(actual)
    actual_clean = actual[mask]
    predicted_clean = predicted[mask]
    
    rmse = np.sqrt(mean_squared_error(actual_clean, predicted_clean))
    return rmse


def calculate_mae(actual, predicted):
    """
    Calculate Mean Absolute Error
    
    Args:
        actual: True ratings
        predicted: Predicted ratings
        
    Returns:
        MAE value
    """
    # Remove NaN values
    mask = ~np.isnan(actual)
    actual_clean = actual[mask]
    predicted_clean = predicted[mask]
    
    mae = mean_absolute_error(actual_clean, predicted_clean)
    return mae


def coverage(predictions, threshold=0):
    """
    Calculate prediction coverage (percentage of non-zero predictions)
    
    Args:
        predictions: Predicted ratings matrix
        threshold: Minimum value to consider as prediction
        
    Returns:
        Coverage percentage
    """
    total_cells = predictions.size
    non_zero = np.sum(predictions > threshold)
    coverage_pct = (non_zero / total_cells) * 100
    return coverage_pct
