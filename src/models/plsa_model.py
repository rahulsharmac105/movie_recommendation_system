"""
PLSA (Probabilistic Latent Semantic Analysis) Recommender
=========================================================
Implements Hofmann (1999) for collaborative filtering with rating prediction.

Generative model:
    P(u, i, r) = sum_z  P(z) * P(u|z) * P(i|z) * N(r; mu_z, 1)

Training : EM algorithm on observed (user, item, rating) triples.
Prediction: r_hat(u,i) = sum_z P(z|u,i) * mu_z
            where P(z|u,i) ∝ P(z)*P(u|z)*P(i|z)

Reference:
    Hofmann, T. (1999). Probabilistic latent semantic analysis.
    Proc. 22nd ACM SIGIR, pp. 50-57.

Author: Ava (COMP8535 Group Project, May 2026)
"""

import time
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def load_movielens(data_path):
    """Load MovieLens u.data and build integer user/item indices."""
    df = pd.read_csv(data_path, sep="\t",
                     names=["user_id", "item_id", "rating", "timestamp"])
    df = df[["user_id", "item_id", "rating"]].copy()
    users = sorted(df["user_id"].unique())
    items = sorted(df["item_id"].unique())
    user2idx = {u: i for i, u in enumerate(users)}
    item2idx = {v: i for i, v in enumerate(items)}
    df["u"] = df["user_id"].map(user2idx)
    df["i"] = df["item_id"].map(item2idx)
    idx2item = {i: v for v, i in item2idx.items()}
    return df, len(users), len(items), user2idx, item2idx, idx2item


class PLSA:
    """
    PLSA collaborative filter with vectorised EM and batch prediction.

    Parameters
    ----------
    n_aspects    : number of latent taste aspects K  (default 15)
    n_iter       : maximum EM iterations             (default 80)
    tol          : relative log-likelihood convergence threshold (default 1e-4)
    random_state : reproducibility seed              (default 42)
    """

    def __init__(self, n_aspects=15, n_iter=80, tol=1e-4, random_state=42):
        self.K    = n_aspects
        self.n_iter = n_iter
        self.tol  = tol
        self.seed = random_state

    def fit(self, train_df, n_users, n_items):
        """Fit PLSA parameters via EM on observed (u, i, rating) triples."""
        K   = self.K
        rng = np.random.RandomState(self.seed)

        us = train_df["u"].values.astype(np.int32)
        vs = train_df["i"].values.astype(np.int32)
        rs = train_df["rating"].values.astype(np.float64)
        N  = len(us)

        # Random initialisation on the probability simplex
        pz  = rng.dirichlet(np.ones(K))                         # [K]
        puz = rng.dirichlet(np.ones(n_users) + 0.1, size=K)    # [K, n_users]
        piz = rng.dirichlet(np.ones(n_items) + 0.1, size=K)    # [K, n_items]
        mu_z = rng.uniform(2.5, 4.0, size=K)                   # [K]

        prev_ll = -np.inf

        for it in range(self.n_iter):
            # E-step: posterior P(z | u_n, i_n, r_n)
            diff2 = (rs[None, :] - mu_z[:, None]) ** 2           # [K, N]
            gauss = np.exp(-0.5 * diff2)                          # [K, N]
            num   = pz[:, None] * puz[:, us] * piz[:, vs] * gauss  # [K, N]
            denom = num.sum(axis=0) + 1e-300                      # [N]
            qz    = num / denom[None, :]                          # [K, N]

            # Marginal log-likelihood for convergence check
            ll = np.log(denom).sum()
            if it > 0 and abs(ll - prev_ll) / (abs(prev_ll) + 1e-10) < self.tol:
                break
            prev_ll = ll

            # M-step: closed-form parameter updates
            qz_sum = qz.sum(axis=1)                               # [K]
            pz = qz_sum / (qz_sum.sum() + 1e-300)

            # Weighted mean rating per aspect
            mu_z = (qz * rs[None, :]).sum(axis=1) / (qz_sum + 1e-300)
            mu_z = np.clip(mu_z, 1.0, 5.0)

            # P(u|z): scatter-accumulate using bincount (vectorised)
            puz_new = np.vstack([
                np.bincount(us, weights=qz[k], minlength=n_users)
                for k in range(K)
            ]) + 1e-300                                           # [K, n_users]
            puz = puz_new / puz_new.sum(axis=1, keepdims=True)

            # P(i|z): same scatter onto item indices
            piz_new = np.vstack([
                np.bincount(vs, weights=qz[k], minlength=n_items)
                for k in range(K)
            ]) + 1e-300                                           # [K, n_items]
            piz = piz_new / piz_new.sum(axis=1, keepdims=True)

        self.pz_       = pz
        self.puz_      = puz
        self.piz_      = piz
        self.mu_z_     = mu_z
        self.n_users_  = n_users
        self.n_items_  = n_items
        self._n_iter_run = it + 1
        return self

    def predict(self, u_idx, i_idx):
        """Predict rating for a single (user, item) pair."""
        joint = self.pz_ * self.puz_[:, u_idx] * self.piz_[:, i_idx]
        p_z_ui = joint / (joint.sum() + 1e-300)
        return float(np.clip(np.dot(p_z_ui, self.mu_z_), 1.0, 5.0))

    def predict_batch(self, u_idxs, i_idxs):
        """Vectorised batch prediction for arrays of (user, item) pairs."""
        joint  = self.pz_[:, None] * self.puz_[:, u_idxs] * self.piz_[:, i_idxs]
        norms  = joint.sum(axis=0) + 1e-300
        p_z_ui = joint / norms[None, :]
        r_hat  = (p_z_ui * self.mu_z_[:, None]).sum(axis=0)
        return np.clip(r_hat, 1.0, 5.0)

    def top_items_per_aspect(self, idx2item, n_top=5):
        """Return top-n most probable items for each latent aspect."""
        return {
            f"Aspect {k+1} (mu={self.mu_z_[k]:.2f})": [
                idx2item.get(int(j), j)
                for j in np.argsort(self.piz_[k])[::-1][:n_top]
            ]
            for k in range(self.K)
        }


def plsa_cross_validate(data_path, n_aspects=15, cv=5, verbose=True):
    """Run K-fold cross-validation for PLSA on a MovieLens dataset."""
    df, n_users, n_items, _, _, _ = load_movielens(data_path)
    N = len(df)

    rng = np.random.RandomState(42)
    indices = rng.permutation(N)
    folds = np.array_split(indices, cv)

    rmses, maes, times = [], [], []
    for fold_idx in range(cv):
        test_idx  = folds[fold_idx]
        train_idx = np.concatenate([folds[j] for j in range(cv) if j != fold_idx])
        train_df  = df.iloc[train_idx].reset_index(drop=True)
        test_df   = df.iloc[test_idx].reset_index(drop=True)

        t0 = time.time()
        model = PLSA(n_aspects=n_aspects, random_state=42)
        model.fit(train_df, n_users, n_items)
        elapsed = time.time() - t0

        # Vectorised evaluation
        u_arr = test_df["u"].values.astype(np.int32)
        i_arr = test_df["i"].values.astype(np.int32)
        preds = model.predict_batch(u_arr, i_arr)
        trues = test_df["rating"].values.astype(np.float64)

        rmse = float(np.sqrt(np.mean((preds - trues) ** 2)))
        mae  = float(np.mean(np.abs(preds - trues)))
        rmses.append(rmse); maes.append(mae); times.append(elapsed)

        if verbose:
            print(f"  Fold {fold_idx+1}/{cv}  RMSE={rmse:.4f}  MAE={mae:.4f}  "
                  f"time={elapsed:.1f}s  iters={model._n_iter_run}")

    return {
        "algorithm": "PLSA",
        "n_aspects":  n_aspects,
        "rmse":       float(np.mean(rmses)),
        "rmse_std":   float(np.std(rmses)),
        "mae":        float(np.mean(maes)),
        "mae_std":    float(np.std(maes)),
        "fit_time":   float(np.mean(times)),
        "cv_folds":   cv,
    }


def sweep_n_aspects(data_path, aspect_values=(5, 10, 15, 20), cv=5):
    """Sweep over aspect counts and return a results DataFrame."""
    rows = []
    for K in aspect_values:
        print(f"\n=== K={K} aspects ===")
        res = plsa_cross_validate(data_path, n_aspects=K, cv=cv, verbose=True)
        rows.append({"n_aspects": K, "rmse": round(res["rmse"], 4),
                     "rmse_std": round(res["rmse_std"], 4),
                     "mae": round(res["mae"], 4),
                     "fit_time": round(res["fit_time"], 2)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys, os
    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/u.data"
    print(f"PLSA 5-fold CV  |  K=15  |  data={data_path}")
    result = plsa_cross_validate(data_path, n_aspects=15, cv=5, verbose=True)
    print(f"\nRMSE = {result['rmse']:.4f} +- {result['rmse_std']:.4f}")
    print(f"MAE  = {result['mae']:.4f} +- {result['mae_std']:.4f}")
    print(f"Time = {result['fit_time']:.2f} s/fold")
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/plsa_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print("Saved -> results/metrics/plsa_results.json")
