"""
Probabilistic Matrix Factorization (PMF) Implementation
"""

import numpy as np

class ProbabilisticMatrixFactorization:
    def __init__(self, n_factors=20, n_epochs=20, lr=0.005, lambda_u=0.02, lambda_v=0.02, random_state=42):
        """
        Initialize PMF model parameters matching the project's SVD protocol.
        """
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.lambda_u = lambda_u  # Regularization for users
        self.lambda_v = lambda_v  # Regularization for items
        self.random_state = random_state
        
        self.U = None  # User latent profiles
        self.V = None  # Item latent profiles
        self.global_mean = 0.0

    def fit(self, R):
        """
        Fit PMF using Stochastic Gradient Descent (SGD).
        R: 2D NumPy array (num_users, num_items) where unobserved entries are np.nan or 0.
        """
        num_users, num_items = R.shape
        rng = np.random.default_rng(self.random_state)
        
        # Identify observed entries
        observed_mask = (~np.isnan(R)) & (R > 0)
        self.global_mean = np.mean(R[observed_mask])
        
        # Initialize latent matrices drawing from a zero-mean normal distribution
        self.U = rng.normal(0, 1.0 / np.sqrt(self.n_factors), (num_users, self.n_factors))
        self.V = rng.normal(0, 1.0 / np.sqrt(self.n_factors), (num_items, self.n_factors))
        
        user_indices, item_indices = np.where(observed_mask)
        num_observed = len(user_indices)
        
        for epoch in range(self.n_epochs):
            permutation = rng.permutation(num_observed)
            for idx in permutation:
                u = user_indices[idx]
                i = item_indices[idx]
                actual_rating = R[u, i]
                
                # Predict rating
                predicted_rating = self.global_mean + np.dot(self.U[u], self.V[i])
                error = actual_rating - predicted_rating
                
                # Gradient update steps with Gaussian prior regularization
                u_old = self.U[u].copy()
                self.U[u] += self.lr * (error * self.V[i] - self.lambda_u * self.U[u])
                self.V[i] += self.lr * (error * u_old - self.lambda_v * self.V[i])
                
        return self

    def predict_all(self, num_users, num_items):
        """
        Generate complete matrix of predictions, bounded on a 1-5 scale.
        """
        R_pred = self.global_mean + np.dot(self.U, self.V.T)
        return np.clip(R_pred, 1.0, 5.0)