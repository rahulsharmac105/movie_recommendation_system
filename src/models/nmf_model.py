"""
NMF-based recommendation model
================================

IMPORTANT — DEPRECATED
-----------------------
This file is an early naive baseline that applies sklearn NMF to the *full*
user-movie matrix after filling unobserved entries with the global mean rating.
That approach is mathematically incorrect for collaborative filtering: dense
mean-filling injects false information into unobserved entries, producing
inflated RMSE (~2.55 on MovieLens-100K).

For the CORRECT NMF implementation used in the final report evaluation
(RMSE = 0.9675 under 5-fold CV), please use:

    from src.models.surprise_models import SurpriseModel
    model = SurpriseModel('NMF', n_factors=20)
    results = model.cross_validate('data/raw/u.data', cv=5)

This file is kept for pedagogical reference alongside notebook 04.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
import warnings

warnings.warn(
    "nmf_model.py uses a naive mean-filled NMF baseline.  "
    "Use src.models.surprise_models.SurpriseModel instead.",
    DeprecationWarning,
    stacklevel=2,
)


class NMFRecommender:
    """
    DEPRECATED — naive NMF on a mean-filled user-movie matrix.
    Kept as a pedagogical baseline; do NOT use for reported results.
    See src/models/surprise_models.py for the correct CF implementation.
    """

    def __init__(self, n_components=20, max_iter=200, random_state=42):
        self.n_components = n_components
        self.max_iter = max_iter
        self.random_state = random_state
        self.W = None   # user factors
        self.H = None   # item factors
        self.fill_value = None

    def fit(self, ratings_matrix):
        """
        Fit NMF on the (mean-filled, non-negative) user-movie matrix.

        Args:
            ratings_matrix: Dense numpy array or DataFrame (users x movies),
                            values in [1, 5]; NaN = not observed.
        """
        if hasattr(ratings_matrix, 'values'):
            matrix = ratings_matrix.values.astype(float)
        else:
            matrix = ratings_matrix.astype(float)

        self.fill_value = np.nanmean(matrix)
        filled = np.where(np.isnan(matrix), self.fill_value, matrix)
        # Shift to [0, max] so NMF non-negativity constraint holds
        filled = np.clip(filled - 1.0, 0, None)

        model = NMF(n_components=self.n_components,
                    max_iter=self.max_iter,
                    random_state=self.random_state)
        self.W = model.fit_transform(filled)
        self.H = model.components_
        return self

    def predict(self, user_idx, item_idx):
        """Predict rating for (user_idx, item_idx)."""
        if self.W is None:
            raise RuntimeError("Call fit() before predict().")
        pred = self.W[user_idx] @ self.H[:, item_idx] + 1.0
        return float(np.clip(pred, 1, 5))

    def reconstruct(self):
        """Return the full reconstructed rating matrix (users x movies)."""
        return np.clip(self.W @ self.H + 1.0, 1, 5)
