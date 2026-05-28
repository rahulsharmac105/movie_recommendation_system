"""
SVD-based recommendation model
================================

IMPORTANT — DEPRECATED
-----------------------
This file is an early naive baseline that applies truncated SVD to the *full*
user-movie matrix after filling unobserved entries with zero.  That approach is
mathematically incorrect for collaborative filtering: zero-filling biases the
decomposition, producing inflated RMSE (~1.08 on MovieLens-100K).

For the CORRECT Funk-SVD implementation used in the final report evaluation
(RMSE = 0.9348 under 5-fold CV), please use:

    from src.models.surprise_models import SurpriseModel
    model = SurpriseModel('SVD', n_factors=20)
    results = model.cross_validate('data/raw/u.data', cv=5)

This file is kept for pedagogical reference alongside notebook 03.
"""

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
import warnings

warnings.warn(
    "svd_model.py uses a naive zero-filled SVD baseline.  "
    "Use src.models.surprise_models.SurpriseModel instead.",
    DeprecationWarning,
    stacklevel=2,
)


class SVDRecommender:
    """
    DEPRECATED — naive truncated SVD on a zero-filled user-movie matrix.
    Kept as a pedagogical baseline; do NOT use for reported results.
    See src/models/surprise_models.py for the correct CF implementation.
    """

    def __init__(self, n_factors=20):
        self.n_factors = n_factors
        self.user_factors = None
        self.item_factors = None
        self.sigma = None
        self.user_mean = None

    def fit(self, ratings_matrix):
        """
        Fit SVD on the (mean-centred, zero-filled) user-movie matrix.

        Args:
            ratings_matrix: Dense numpy array or DataFrame (users x movies)
        """
        if hasattr(ratings_matrix, 'values'):
            matrix = ratings_matrix.values.astype(float)
        else:
            matrix = ratings_matrix.astype(float)

        self.user_mean = np.nanmean(matrix, axis=1, keepdims=True)
        centred = np.where(np.isnan(matrix), 0, matrix - self.user_mean)

        k = min(self.n_factors, min(centred.shape) - 1)
        U, sigma, Vt = svds(centred, k=k)
        # svds returns in ascending order — reverse for descending
        idx = np.argsort(sigma)[::-1]
        self.user_factors = U[:, idx]
        self.sigma = sigma[idx]
        self.item_factors = Vt[idx, :]
        return self

    def predict(self, user_idx, item_idx):
        """Predict rating for (user_idx, item_idx) using reconstructed matrix."""
        if self.user_factors is None:
            raise RuntimeError("Call fit() before predict().")
        pred = (self.user_factors[user_idx]
                * self.sigma
                @ self.item_factors[:, item_idx])
        pred += self.user_mean[user_idx, 0]
        return float(np.clip(pred, 1, 5))

    def reconstruct(self):
        """Return the full reconstructed rating matrix (users x movies)."""
        return (self.user_factors * self.sigma) @ self.item_factors + self.user_mean
