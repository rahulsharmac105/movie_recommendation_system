"""
Data preprocessing utilities
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def create_user_movie_matrix(ratings_df):
    """
    Create user-movie rating matrix
    
    Args:
        ratings_df: DataFrame with user_id, movie_id, rating columns
        
    Returns:
        Pivot table with users as rows, movies as columns, ratings as values
    """
    user_movie_matrix = ratings_df.pivot(index='user_id',
                                          columns='movie_id',
                                          values='rating')
    return user_movie_matrix


def split_train_test(ratings_df, test_size=0.2, random_state=42):
    """
    Split ratings data into train and test sets
    
    Args:
        ratings_df: DataFrame with ratings
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        
    Returns:
        train_df, test_df
    """
    train, test = train_test_split(ratings_df, 
                                    test_size=test_size, 
                                    random_state=random_state)
    return train, test


def fill_missing_values(matrix, fill_value=0):
    """
    Fill missing values in user-movie matrix
    
    Args:
        matrix: User-movie matrix with NaN values
        fill_value: Value to fill NaN with (default: 0)
        
    Returns:
        Matrix with filled values
    """
    return matrix.fillna(fill_value)
