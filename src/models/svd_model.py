"""
SVD-based recommendation model
"""

import numpy as np
from scipy.sparse.linalg import svds
from sklearn.decomposition import TruncatedSVD


class SVDRecommender:
    """
    Movie recommender using Singular Value Decomposition
    """
    
    def __init__(self, n_factors=20):
        """
        Initialize SVD recommender
        
        Args:
            n_factors: Number of latent factors
        """
        self.n_factors = n_factors
        self.user_factors = None
        self.movie_factors = None
        self.mean_rating = None
        
    def fit(self, user_movie_matrix):
        """
        Fit SVD model to user-movie matrix
        
        Args:
            user_movie_matrix: User-movie rating matrix (users × movies)
        """
        # Fill NaN with 0 for SVD
        matrix = user_movie_matrix.fillna(0).values
        
        # Calculate mean rating
        self.mean_rating = np.mean(matrix[matrix > 0])
        
        # Center the matrix
        matrix_centered = matrix - self.mean_rating
        
        # Perform SVD
        U, sigma, Vt = svds(matrix_centered, k=self.n_factors)
        
        # Store factors
        self.user_factors = U
        self.sigma = np.diag(sigma)
        self.movie_factors = Vt.T
        
    def predict(self):
        """
        Predict ratings for all user-movie pairs
        
        Returns:
            Predicted ratings matrix
        """
        predictions = np.dot(np.dot(self.user_factors, self.sigma), 
                            self.movie_factors.T)
        predictions += self.mean_rating
        
        # Clip predictions to valid rating range [1, 5]
        predictions = np.clip(predictions, 1, 5)
        
        return predictions
