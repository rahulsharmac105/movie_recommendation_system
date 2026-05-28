"""
Recommendation models using the Surprise library.
Provides properly implemented SVD (Funk-SVD), NMF, SVD++,
and KNN-based collaborative filtering with correct sparse-matrix handling.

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
from surprise.model_selection import cross_validate, KFold


# Algorithm registry
ALGORITHMS = {
    'SVD':              SVD,
    'SVDpp':            SVDpp,
    'NMF':              NMF,
    'BaselineOnly':     BaselineOnly,
    'KNNBasic_user':    lambda **kw: KNNBasic(sim_options={'user_based': True,  'name': 'pearson_baseline'}, **kw),
    'KNNBasic_item':    lambda **kw: KNNBasic(sim_options={'user_based': False, 'name': 'pearson_baseline'}, **kw),
    'KNNMeans_user':    lambda **kw: KNNWithMeans(sim_options={'user_based': True,  'name': 'pearson_baseline'}, **kw),
    'KNNMeans_item':    lambda **kw: KNNWithMeans(sim_options={'user_based': False, 'name': 'pearson_baseline'}, **kw),
    'KNNBaseline_user': lambda **kw: KNNBaseline(sim_options={'user_based': True,  'name': 'pearson_baseline'}, **kw),
    'KNNBaseline_item': lambda **kw: KNNBaseline(sim_options={'user_based': False, 'name': 'pearson_baseline'}, **kw),
}


def load_movielens(data_path: str) -> Dataset:
    """Load MovieLens u.data into a Surprise Dataset."""
    reader = Reader(line_format='user item rating timestamp',
                    sep='\t', rating_scale=(1, 5))
    return Dataset.load_from_file(data_path, reader=reader)


class SurpriseModel:
    """Unified wrapper for Surprise-based CF algorithms."""

    def __init__(self, algorithm: str = 'SVD', **algo_params):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm '{algorithm}'. Choose from: {list(ALGORITHMS.keys())}")
        self.algorithm_name = algorithm
        self.algo_params    = algo_params
        self.algo_class     = ALGORITHMS[algorithm]
        self.model          = None
        self.cv_results     = None

    def _build(self):
        if callable(self.algo_class) and not isinstance(self.algo_class, type):
            return self.algo_class(**self.algo_params)
        return self.algo_class(**self.algo_params)

    def cross_validate(self,
                       data_path: str,
                       cv: int = 5,
                       random_state: int = 42,
                       verbose: bool = True) -> dict:
        """
        Run k-fold CV with an explicit KFold(random_state=42) splitter
        so fold assignments are identical across every run.
        """
        data = load_movielens(data_path)
        algo = self._build()
        kf   = KFold(n_splits=cv, random_state=random_state, shuffle=True)

        t0      = time.time()
        results = cross_validate(algo, data, measures=['RMSE', 'MAE'], cv=kf, verbose=verbose)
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

    def fit(self, data_path: str):
        """Fit on full dataset for inference."""
        data         = load_movielens(data_path)
        trainset     = data.build_full_trainset()
        self.model   = self._build()
        self.model.fit(trainset)
        return self

    def predict(self, user_id: str, item_id: str) -> float:
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        return self.model.predict(str(user_id), str(item_id)).est

    def top_n_recommendations(self, user_id: str, item_ids: list, n: int = 10) -> list:
        if self.model is None:
            raise RuntimeError("Call fit() before top_n_recommendations().")
        preds = [(iid, self.predict(user_id, iid)) for iid in item_ids]
        preds.sort(key=lambda x: x[1], reverse=True)
        return preds[:n]

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        print(f"Model saved to {path}")

    @staticmethod
    def load(path: str) -> 'SurpriseModel':
        with open(path, 'rb') as f:
            return pickle.load(f)


def sweep_n_factors(algorithm: str,
                    data_path: str,
                    n_factor_values: list = None,
                    cv: int = 5) -> pd.DataFrame:
    """Sweep over n_factors; return RMSE/MAE/time DataFrame."""
    if n_factor_values is None:
        n_factor_values = [5, 10, 20, 30, 50, 100]

    rows = []
    for k in n_factor_values:
        print(f"\n[sweep] {algorithm} n_factors={k}")
        model = SurpriseModel(algorithm, n_factors=k, random_state=42)
        res   = model.cross_validate(data_path, cv=cv, verbose=False)
        rows.append({'n_factors': k, 'rmse': res['rmse'], 'rmse_std': res['rmse_std'],
                     'mae': res['mae'], 'mae_std': res['mae_std'], 'fit_time': res['fit_time']})
        print(f"  RMSE={res['rmse']:.4f} +/- {res['rmse_std']:.4f}  MAE={res['mae']:.4f}  time={res['fit_time']:.2f}s")
    return pd.DataFrame(rows)


def run_all_algorithms(data_path: str, cv: int = 5, save_dir: str = None) -> pd.DataFrame:
    """Run CV for all algorithms; return summary DataFrame sorted by RMSE."""
    import json

    rows = []
    for name in ALGORITHMS:
        print(f"\n{'='*55}\n  Running: {name}\n{'='*55}")
        try:
            if name in ('SVD', 'SVDpp', 'NMF'):
                model = SurpriseModel(name, n_factors=20, random_state=42)
            else:
                model = SurpriseModel(name)

            res = model.cross_validate(data_path, cv=cv, verbose=False)
            rows.append({'Algorithm': name,
                         'RMSE': round(res['rmse'], 4),
                         'RMSE_std': round(res['rmse_std'], 4),
                         'MAE': round(res['mae'], 4),
                         'MAE_std': round(res['mae_std'], 4),
                         'Fit Time (s)': round(res['fit_time'], 3)})

            if save_dir:
                path     = Path(save_dir) / f"{name}_results.json"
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
