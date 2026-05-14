"""
Recommendation models using the Surprise library.
Provides properly implemented SVD (Funk-SVD), NMF, SVD++,
and KNN-based collaborative filtering — all with correct
handling of sparse rating matrices.

Usage:
    from src.models.surprise_models import SurpriseModel
    model = SurpriseModel('SVD', n_factors=20)
    results = model.cross_validate(data_path='data/raw/u.data')
"""

import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from surprise import (
    Dataset, Reader,
    SVD, SVDpp, NMF,
    KNNBasic, KNNWithMeans, KNNBaseline,
    BaselineOnly
)
from surprise.model_selection import cross_validate, GridSearchCV


# ─────────────────────────────────────────────────────────────────────────────
# Algorithm registry
# ─────────────────────────────────────────────────────────────────────────────
ALGORITHMS = {
    'SVD':           SVD,
    'SVDpp':         SVDpp,
    'NMF':           NMF,
    'BaselineOnly':  BaselineOnly,
    'KNNBasic_user':    lambda **kw: KNNBasic(sim_options={'user_based': True,  'name': 'pearson_baseline'}, **kw),
    'KNNBasic_item':    lambda **kw: KNNBasic(sim_options={'user_based': False, 'name': 'pearson_baseline'}, **kw),
    'KNNMeans_user':    lambda **kw: KNNWithMeans(sim_options={'user_based': True,  'name': 'pearson_baseline'}, **kw),
    'KNNMeans_item':    lambda **kw: KNNWithMeans(sim_options={'user_based': False, 'name': 'pearson_baseline'}, **kw),
    'KNNBaseline_user': lambda **kw: KNNBaseline(sim_options={'user_based': True,  'name': 'pearson_baseline'}, **kw),
    'KNNBaseline_item': lambda **kw: KNNBaseline(sim_options={'user_based': False, 'name': 'pearson_baseline'}, **kw),
}


# ─────────────────────────────────────────────────────────────────────────────
# Helper: load MovieLens data
# ─────────────────────────────────────────────────────────────────────────────
def load_movielens(data_path: str) -> Dataset:
    """
    Load MovieLens u.data file into a Surprise Dataset.

    Args:
        data_path: Path to u.data (tab-separated: user_id, item_id, rating, timestamp)

    Returns:
        Surprise Dataset object
    """
    reader = Reader(line_format='user item rating timestamp',
                    sep='\t', rating_scale=(1, 5))
    return Dataset.load_from_file(data_path, reader=reader)


# ─────────────────────────────────────────────────────────────────────────────
# SurpriseModel wrapper
# ─────────────────────────────────────────────────────────────────────────────
class SurpriseModel:
    """
    Unified wrapper for all Surprise-based recommendation algorithms.

    Parameters
    ----------
    algorithm : str
        One of the keys in ALGORITHMS.
    **algo_params : dict
        Hyper-parameters passed directly to the algorithm constructor
        (e.g. n_factors=20, n_epochs=20).
    """

    def __init__(self, algorithm: str = 'SVD', **algo_params):
        if algorithm not in ALGORITHMS:
            raise ValueError(
                f"Unknown algorithm '{algorithm}'. "
                f"Choose from: {list(ALGORITHMS.keys())}"
            )
        self.algorithm_name = algorithm
        self.algo_params = algo_params
        self.algo_class = ALGORITHMS[algorithm]
        self.model = None
        self.cv_results = None

    def _build(self):
        """Instantiate the algorithm with stored params."""
        if callable(self.algo_class) and not isinstance(self.algo_class, type):
            # Lambda factory (KNN variants)
            return self.algo_class(**self.algo_params)
        return self.algo_class(**self.algo_params)

    # ── Cross-validation ────────────────────────────────────────────────────
    def cross_validate(self,
                       data_path: str,
                       cv: int = 5,
                       verbose: bool = True) -> dict:
        """
        Run k-fold cross-validation and return mean RMSE and MAE.

        Args:
            data_path : path to u.data
            cv        : number of folds (default 5)
            verbose   : print progress

        Returns:
            dict with keys: algorithm, rmse, mae, train_time, test_time, cv_results
        """
        data = load_movielens(data_path)
        algo = self._build()

        t0 = time.time()
        results = cross_validate(
            algo, data,
            measures=['RMSE', 'MAE'],
            cv=cv,
            verbose=verbose
        )
        elapsed = time.time() - t0

        summary = {
            'algorithm':  self.algorithm_name,
            'params':     self.algo_params,
            'rmse':       float(np.mean(results['test_rmse'])),
            'rmse_std':   float(np.std(results['test_rmse'])),
            'mae':        float(np.mean(results['test_mae'])),
            'mae_std':    float(np.std(results['test_mae'])),
            'fit_time':   float(np.mean(results['fit_time'])),
            'test_time':  float(np.mean(results['test_time'])),
            'total_time': elapsed,
            'cv_folds':   cv,
            'cv_results': results
        }
        self.cv_results = summary
        return summary

    # ── Fit on full dataset ─────────────────────────────────────────────────
    def fit(self, data_path: str):
        """Fit the model on the full dataset (for generating recommendations)."""
        data = load_movielens(data_path)
        trainset = data.build_full_trainset()
        self.model = self._build()
        self.model.fit(trainset)
        return self

    # ── Predict ─────────────────────────────────────────────────────────────
    def predict(self, user_id: str, item_id: str) -> float:
        """Return predicted rating for (user_id, item_id)."""
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        pred = self.model.predict(str(user_id), str(item_id))
        return pred.est

    def top_n_recommendations(self,
                               user_id: str,
                               item_ids: list,
                               n: int = 10) -> list:
        """
        Return top-N item recommendations for a given user.

        Args:
            user_id  : user identifier
            item_ids : list of candidate item ids
            n        : number of recommendations

        Returns:
            List of (item_id, predicted_rating) sorted by rating descending
        """
        if self.model is None:
            raise RuntimeError("Call fit() before top_n_recommendations().")
        preds = [(iid, self.predict(user_id, iid)) for iid in item_ids]
        preds.sort(key=lambda x: x[1], reverse=True)
        return preds[:n]

    # ── Persistence ─────────────────────────────────────────────────────────
    def save(self, path: str):
        """Save the fitted model to a pickle file."""
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        print(f"Model saved to {path}")

    @staticmethod
    def load(path: str) -> 'SurpriseModel':
        """Load a previously saved SurpriseModel."""
        with open(path, 'rb') as f:
            return pickle.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Hyperparameter sweep helpers
# ─────────────────────────────────────────────────────────────────────────────
def sweep_n_factors(algorithm: str,
                    data_path: str,
                    n_factor_values: list = None,
                    cv: int = 5) -> pd.DataFrame:
    """
    Sweep over n_factors and return a DataFrame of RMSE/MAE/time results.

    Args:
        algorithm      : 'SVD', 'SVDpp', or 'NMF'
        data_path      : path to u.data
        n_factor_values: list of factor counts to try (default [5,10,20,30,50,100])
        cv             : number of CV folds

    Returns:
        DataFrame with columns: n_factors, rmse, mae, fit_time
    """
    if n_factor_values is None:
        n_factor_values = [5, 10, 20, 30, 50, 100]

    rows = []
    for k in n_factor_values:
        print(f"\n[sweep] {algorithm} with n_factors={k}")
        model = SurpriseModel(algorithm, n_factors=k)
        res = model.cross_validate(data_path, cv=cv, verbose=False)
        rows.append({
            'n_factors': k,
            'rmse':      res['rmse'],
            'rmse_std':  res['rmse_std'],
            'mae':       res['mae'],
            'mae_std':   res['mae_std'],
            'fit_time':  res['fit_time']
        })
        print(f"  RMSE={res['rmse']:.4f} ± {res['rmse_std']:.4f}  "
              f"MAE={res['mae']:.4f}  time={res['fit_time']:.2f}s")

    return pd.DataFrame(rows)


def run_all_algorithms(data_path: str,
                       cv: int = 5,
                       save_dir: str = None) -> pd.DataFrame:
    """
    Run cross-validation for all algorithms and return a summary DataFrame.

    Args:
        data_path : path to u.data
        cv        : number of CV folds
        save_dir  : if provided, saves individual results as JSON

    Returns:
        DataFrame sorted by RMSE
    """
    import json

    rows = []
    for name in ALGORITHMS:
        print(f"\n{'='*55}")
        print(f"  Running: {name}")
        print(f"{'='*55}")
        try:
            # For MF methods use n_factors=20; KNN use defaults
            if name in ('SVD', 'SVDpp', 'NMF'):
                model = SurpriseModel(name, n_factors=20)
            else:
                model = SurpriseModel(name)

            res = model.cross_validate(data_path, cv=cv, verbose=False)

            rows.append({
                'Algorithm': name,
                'RMSE':      round(res['rmse'], 4),
                'RMSE_std':  round(res['rmse_std'], 4),
                'MAE':       round(res['mae'], 4),
                'MAE_std':   round(res['mae_std'], 4),
                'Fit Time (s)': round(res['fit_time'], 3)
            })

            if save_dir:
                path = Path(save_dir) / f"{name}_results.json"
                # Remove non-serializable cv_results before saving
                saveable = {k: v for k, v in res.items() if k != 'cv_results'}
                path.write_text(json.dumps(saveable, indent=2))
                print(f"  Saved to {path}")

        except Exception as e:
            print(f"  ERROR: {e}")
            rows.append({'Algorithm': name, 'RMSE': None, 'MAE': None})

    df = pd.DataFrame(rows)
    if 'RMSE' in df.columns:
        df = df.sort_values('RMSE').reset_index(drop=True)
    return df
