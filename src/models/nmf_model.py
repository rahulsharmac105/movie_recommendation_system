"""
NMF-based recommendation model
"""

import numpy as np
from sklearn.decomposition import NMF


class NMFRecommender:
    """
    Movie recommender using Non-negative Matrix Factorization
    """
    
    def __init__(self, n_components=20, max_iter=200, random_state=42):
        """
        Initialize NMF recommender
        
        Args:
            n_components: Number of latent components
            max_iter: Maximum number of iterations
            random_state: Random seed
        """
        self.n_components = n_components
        self.model = NMF(n_components=n_components, 
                        max_iter=max_iter, 
                        random_state=random_state,
                        init='random')
        self.user_factors = None
        self.movie_factors = None
        
    def fit(self, user_movie_matrix):
        """
        Fit NMF model to user-movie matrix
        
        Args:
            user_movie_matrix: User-movie rating matrix (users × movies)
        """
        # NMF requires non-negative values, fill NaN with 0
        matrix = user_movie_matrix.fillna(0).values
        
        # Ensure all values are non-negative
        matrix = np.maximum(matrix, 0)
        
        # Fit NMF
        self.user_factors = self.model.fit_transform(matrix)
        self.movie_factors = self.model.components_.T
        
    def predict(self):
        """
        Predict ratings for all user-movie pairs
        
        Returns:
            Predicted ratings matrix
        """
        predictions = np.dot(self.user_factors, self.movie_factors.T)
        
        # Clip predictions to valid rating range [1, 5]
        predictions = np.clip(predictions, 1, 5)
        
        return predictions
