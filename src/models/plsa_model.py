"""
PLSA (Probabilistic Latent Semantic Analysis) Recommender
=========================================================
Implements Hofmann (1999) for collaborative filtering with rating prediction.

Generative model:
    P(u, i, r) ∝ Σ_z  P(z) · P(u|z) · P(i|z) · P(r|z)

Training : EM algorithm on observed (user, item, rating) triples.
Prediction:  r̂(u,i) = Σ_z P(z|u,i) · μ_z
             where μ_z = E[rating | aspect z]

This gives predicted ratings on the same [1–5] scale as the data.

Reference:
    Hofmann, T. (1999). Probabilistic latent semantic analysis.
    Proc. 22nd ACM SIGIR, pp. 50–57.

Author : Ava (COMP8535 Group Project, May 2026)
"""

import time, json, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ── Data loader ──────────────────────────────────────────────────────────────
def load_movielens(data_path: str):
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


# ── PLSA core ────────────────────────────────────────────────────────────────
class PLSA:
    """
    PLSA recommender with aspect-mean rating prediction.

    Parameters
    ----------
    n_aspects    : K latent aspects  (default 15)
    n_iter       : max EM iterations (default 80)
    tol          : log-likelihood convergence threshold (default 1e-3)
    random_state : seed for reproducibility (default 42)
    """

    def __init__(self, n_aspects=15, n_iter=80, tol=1e-3, random_state=42):
        self.K  = n_aspects
        self.n_iter = n_iter
        self.tol    = tol
        self.seed   = random_state

    # ────────────────────────────────────────────────────────────────────────
    def fit(self, train_df: pd.DataFrame, n_users: int, n_items: int):
        """Fit PLSA via EM. train_df must have columns u, i, rating."""
        K   = self.K
        rng = np.random.RandomState(self.seed)

        us = train_df["u"].values.astype(np.int32)
        vs = train_df["i"].values.astype(np.int32)
        rs = train_df["rating"].values.astype(np.float64)
        N  = len(us)

        # ── initialise ───────────────────────────────────────────────────────
        # P(z)   [K]
        pz  = rng.dirichlet(np.ones(K))
        # P(u|z) [K, n_users]
        puz = rng.dirichlet(np.ones(n_users) + 0.1, size=K)
        # P(i|z) [K, n_items]
        piz = rng.dirichlet(np.ones(n_items) + 0.1, size=K)
        # μ_z: mean rating per aspect [K]
        mu_z = rng.uniform(2.5, 4.0, size=K)

        prev_ll = -np.inf

        for _ in range(self.n_iter):
            # ── E-step: P(z | u, i, r)  [K, N] ─────────────────────────────
            # Gaussian-like likelihood: exp(-0.5*(r-mu_z)^2) per aspect
            diff2 = (rs[None, :] - mu_z[:, None]) ** 2     # [K, N]
            likelihood = np.exp(-0.5 * diff2)               # [K, N]
            num = pz[:, None] * puz[:, us] * piz[:, vs] * likelihood
            denom = num.sum(axis=0) + 1e-300                # [N]
            qz = num / denom[None, :]                       # [K, N]  posterior

            # ── log-likelihood ───────────────────────────────────────────────
            ll = np.log(denom).sum()
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

            # ── M-step ───────────────────────────────────────────────────────
            # P(z)
            pz = qz.sum(axis=1)
            pz /= pz.sum() + 1e-300

            # μ_z  (weighted mean rating per aspect)
            mu_z = (qz * rs[None, :]).sum(axis=1) / (qz.sum(axis=1) + 1e-300)
            mu_z = np.clip(mu_z, 1.0, 5.0)

            # P(u|z)  [K, n_users]
            puz_new = np.zeros((K, n_users), dtype=np.float64)
            for k in range(K):
                np.add.at(puz_new[k], us, qz[k])
            puz_new += 1e-300
            puz = puz_new / puz_new.sum(axis=1, keepdims=True)

            # P(i|z)  [K, n_items]
            piz_new = np.zeros((K, n_items), dtype=np.float64)
            for k in range(K):
                np.add.at(piz_new[k], vs, qz[k])
            piz_new += 1e-300
            piz = piz_new / piz_new.sum(axis=1, keepdims=True)

        self.pz_   = pz
        self.puz_  = puz
        self.piz_  = piz
        self.mu_z_ = mu_z
        self.n_users_ = n_users
        self.n_items_ = n_items
        return self

    # ────────────────────────────────────────────────────────────────────────
    def predict(self, u_idx: int, i_idx: int) -> float:
        """Predicted rating = Σ_z P(z|u,i) · μ_z, clipped to [1,5]."""
        # P(z, u, i) ∝ P(z) · P(u|z) · P(i|z)
        joint = self.pz_ * self.puz_[:, u_idx] * self.piz_[:, i_idx]
        norm  = joint.sum() + 1e-300
        p_z_given_ui = joint / norm                    # posterior P(z|u,i)
        r_hat = float(np.dot(p_z_given_ui, self.mu_z_))
        return float(np.clip(r_hat, 1.0, 5.0))

    def top_items_per_aspect(self, idx2item: dict, n_top: int = 5) -> dict:
        """Top-n item IDs for each latent aspect."""
        results = {}
        for k in range(self.K):
            top_idx = np.argsort(self.piz_[k])[::-1][:n_top]
            results[f"Aspect {k+1} (mu={self.mu_z_[k]:.2f})"] = \
                [idx2item.get(int(idx), idx) for idx in top_idx]
        return results


# ── K-fold cross-validation ──────────────────────────────────────────────────
def plsa_cross_validate(data_path: str, n_aspects: int = 15,
                        cv: int = 5, verbose: bool = True) -> dict:
    df, n_users, n_items, u2i, i2i, idx2item = load_movielens(data_path)
    N = len(df)
    rng = np.random.RandomState(42)
    indices = np.arange(N)
    rng.shuffle(indices)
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

        preds = np.array([model.predict(int(r.u), int(r.i))
                          for r in test_df.itertuples()])
        trues = test_df["rating"].values.astype(float)
        rmse  = float(np.sqrt(np.mean((preds - trues) ** 2)))
        mae   = float(np.mean(np.abs(preds - trues)))
        rmses.append(rmse); maes.append(mae); times.append(elapsed)

        if verbose:
            print(f"  Fold {fold_idx+1}/{cv}  RMSE={rmse:.4f}  MAE={mae:.4f}  time={elapsed:.1f}s")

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


# ── Aspect sweep ─────────────────────────────────────────────────────────────
def sweep_n_aspects(data_path: str, aspect_values=(5, 10, 15, 20),
                    cv: int = 5) -> pd.DataFrame:
    rows = []
    for K in aspect_values:
        print(f"\n=== K={K} aspects ===")
        res = plsa_cross_validate(data_path, n_aspects=K, cv=cv, verbose=True)
        rows.append({"n_aspects": K, "rmse": round(res["rmse"], 4),
                     "rmse_std": round(res["rmse_std"], 4),
                     "mae": round(res["mae"], 4),
                     "fit_time": round(res["fit_time"], 2)})
    return pd.DataFrame(rows)


# ── Self-test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, os
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/u.data"
    print(f"PLSA 5-fold CV on {path}  K=15")
    result = plsa_cross_validate(path, n_aspects=15, cv=5, verbose=True)
    print(f"\nRMSE = {result['rmse']:.4f} +- {result['rmse_std']:.4f}")
    print(f"MAE  = {result['mae']:.4f} +- {result['mae_std']:.4f}")
    print(f"Time = {result['fit_time']:.2f}s per fold")
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/plsa_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print("Saved -> results/metrics/plsa_results.json")
