"""
Data loading utilities for MovieLens dataset
"""

import pandas as pd
import numpy as np


def load_ratings(filepath='data/raw/u.data'):
    """
    Load ratings data from u.data file
    
    Args:
        filepath: Path to u.data file
        
    Returns:
        DataFrame with columns: user_id, movie_id, rating, timestamp
    """
    ratings = pd.read_csv(filepath, 
                          sep='\t', 
                          names=['user_id', 'movie_id', 'rating', 'timestamp'])
    return ratings


def load_movies(filepath='data/raw/u.item'):
    """
    Load movie information from u.item file
    
    Args:
        filepath: Path to u.item file
        
    Returns:
        DataFrame with movie_id, title, and genre information
    """
    movies = pd.read_csv(filepath, 
                         sep='|', 
                         encoding='latin-1',
                         names=['movie_id', 'title', 'release_date', 'video_release_date', 
                                'IMDb_URL', 'unknown', 'Action', 'Adventure', 'Animation',
                                'Children', 'Comedy', 'Crime', 'Documentary', 'Drama', 
                                'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery', 
                                'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'])
    return movies


def load_users(filepath='data/raw/u.user'):
    """
    Load user demographic information
    
    Args:
        filepath: Path to u.user file
        
    Returns:
        DataFrame with user_id, age, gender, occupation, zip_code
    """
    users = pd.read_csv(filepath,
                        sep='|',
                        names=['user_id', 'age', 'gender', 'occupation', 'zip_code'])
    return users
