"""
Standard recommender-system evaluation metrics.

These functions implement one fixed evaluation standard used by
notebooks/09_standard_evaluation_and_hybrid.ipynb so that every base model
AND the hybrid are scored identically.

Rating metrics  : rmse, mae
Ranking metrics : precision_at_k, recall_at_k, hit_rate_at_k, ndcg_at_k
Catalogue metric: catalog_coverage
Orchestrators   : evaluate_rating_predictions, evaluate_top_n

Conventions
-----------
* A movie is "relevant" if its true rating >= RELEVANCE_THRESHOLD (default 4).
* k defaults to 10.
* recommended_items : ranked list of item ids (best first).
* relevant_items    : set/list of relevant item ids for that user.
"""

import numpy as np
import pandas as pd

RELEVANCE_THRESHOLD = 4
DEFAULT_K = 10


# --------------------------------------------------------------------------- #
# Rating-prediction metrics
# --------------------------------------------------------------------------- #
def rmse(y_true, y_pred):
    """Root Mean Squared Error. Lower is better."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    """Mean Absolute Error. Lower is better."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


# --------------------------------------------------------------------------- #
# Ranking metrics (per user)
# --------------------------------------------------------------------------- #
def precision_at_k(recommended_items, relevant_items, k=DEFAULT_K):
    """Fraction of the top-k recommendations that are relevant. Divides by k."""
    if k <= 0:
        return 0.0
    rel = set(relevant_items)
    top_k = list(recommended_items)[:k]
    hits = sum(1 for it in top_k if it in rel)
    return hits / k


def recall_at_k(recommended_items, relevant_items, k=DEFAULT_K):
    """Fraction of all relevant items captured in the top-k. Divides by #relevant."""
    rel = set(relevant_items)
    if len(rel) == 0:
        return 0.0
    top_k = list(recommended_items)[:k]
    hits = sum(1 for it in top_k if it in rel)
    return hits / len(rel)


def hit_rate_at_k(recommended_items, relevant_items, k=DEFAULT_K):
    """1.0 if at least one relevant item is in the top-k, else 0.0."""
    rel = set(relevant_items)
    if len(rel) == 0:
        return 0.0
    top_k = list(recommended_items)[:k]
    return 1.0 if any(it in rel for it in top_k) else 0.0


def ndcg_at_k(recommended_items, item_true_ratings, k=DEFAULT_K):
    """
    Normalised Discounted Cumulative Gain with graded relevance.

    recommended_items : ranked item ids (best first).
    item_true_ratings : dict {item_id -> true rating}. Items not in the dict
                        (i.e. sampled negatives with no held-out rating) get 0.
    Gain uses the true rating value directly as graded relevance.
    """
    if k <= 0:
        return 0.0
    top_k = list(recommended_items)[:k]

    # DCG of the produced ranking
    dcg = 0.0
    for rank, it in enumerate(top_k):
        gain = float(item_true_ratings.get(it, 0.0))
        dcg += gain / np.log2(rank + 2)  # rank 0 -> log2(2)=1

    # Ideal DCG: best-possible ordering of the true graded relevances
    ideal_gains = sorted(item_true_ratings.values(), reverse=True)[:k]
    idcg = 0.0
    for rank, gain in enumerate(ideal_gains):
        idcg += float(gain) / np.log2(rank + 2)

    if idcg == 0:
        return 0.0
    return dcg / idcg


# --------------------------------------------------------------------------- #
# Catalogue metric (across all users)
# --------------------------------------------------------------------------- #
def catalog_coverage(all_user_recommendations, all_items):
    """
    Fraction of the catalogue that appears in at least one user's recommendation
    list. all_user_recommendations : list of ranked-id lists (one per user).
    """
    total = len(set(all_items))
    if total == 0:
        return 0.0
    recommended = set()
    for rec in all_user_recommendations:
        recommended.update(rec)
    return len(recommended) / total


# --------------------------------------------------------------------------- #
# Orchestrators
# --------------------------------------------------------------------------- #
def evaluate_rating_predictions(prediction_df):
    """
    prediction_df columns: user_id, item_id, true_rating, predicted_rating
    Returns {'RMSE': ..., 'MAE': ...} over all rows.
    """
    return {
        "RMSE": rmse(prediction_df["true_rating"], prediction_df["predicted_rating"]),
        "MAE": mae(prediction_df["true_rating"], prediction_df["predicted_rating"]),
    }


def evaluate_top_n(
    score_fn,
    train_df,
    test_df,
    all_items,
    k=DEFAULT_K,
    n_negative=100,
    relevance_threshold=RELEVANCE_THRESHOLD,
    seed=42,
):
    """
    Unified top-N evaluation with a shared candidate set per user.

    score_fn(user_id, item_id) -> predicted score (already clipped is fine).

    For each user that has at least one relevant test item:
      candidates = shuffled(relevant test items
                   + n_negative items the user did NOT rate in training)
      Ties are broken randomly so constant-score models such as GlobalMean
      do not receive an unfair advantage from candidate ordering.

    Returns (mean_metrics_dict, all_user_recommendations) where
    mean_metrics_dict has Precision@K, Recall@K, NDCG@K, HitRate@K, Coverage@K.
    """
    rng = np.random.default_rng(seed)
    all_items = list(all_items)
    item_set = set(all_items)

    train_by_user = train_df.groupby("user_id")["item_id"].apply(set).to_dict()

    precisions, recalls, ndcgs, hits = [], [], [], []
    all_recs = []

    # iterate users deterministically
    for user_id, grp in test_df.groupby("user_id"):
        seen_train = train_by_user.get(user_id, set())

        # relevant held-out items
        relevant = grp[grp["rating"] >= relevance_threshold]
        relevant_items = list(relevant["item_id"].values)
        if len(relevant_items) == 0:
            continue  # no positive to retrieve -> skip (standard practice)

        # graded relevance from true ratings (used by NDCG and to mark hits)
        item_true = dict(zip(grp["item_id"].values, grp["rating"].values))

        # sample negatives: items not seen in training and not held-out positives
        held_out = set(grp["item_id"].values)
        forbidden = seen_train | held_out
        negative_pool = [it for it in all_items if it not in forbidden]

        if len(negative_pool) > n_negative:
            neg_idx = rng.choice(len(negative_pool), size=n_negative, replace=False)
            negatives = [negative_pool[i] for i in neg_idx]
        else:
            negatives = negative_pool

        # IMPORTANT FIX:
        # Previously this was:
        #     candidates = list(relevant_items) + negatives
        #
        # That placed relevant items first. Since Python sorting is stable,
        # a constant-score model like GlobalMean kept those relevant items
        # at the top when all scores were tied, producing fake high P@10/NDCG@10.
        #
        # We now shuffle candidates and add a random tie-breaker below.
        candidates = list(set(relevant_items) | set(negatives))
        rng.shuffle(candidates)

        # score and rank
        # The third value is a random tie-breaker used only when scores are equal.
        # This preserves normal ranking behaviour for real models while making
        # constant-score baselines fair.
        scored = [(it, score_fn(user_id, it), rng.random()) for it in candidates]
        scored.sort(key=lambda x: (x[1], x[2]), reverse=True)

        ranked = [it for it, _, _ in scored]
        top_k = ranked[:k]
        all_recs.append(top_k)

        precisions.append(precision_at_k(ranked, relevant_items, k))
        recalls.append(recall_at_k(ranked, relevant_items, k))
        hits.append(hit_rate_at_k(ranked, relevant_items, k))
        ndcgs.append(ndcg_at_k(ranked, item_true, k))

    metrics = {
        f"Precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"Recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"NDCG@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"HitRate@{k}": float(np.mean(hits)) if hits else 0.0,
        f"Coverage@{k}": catalog_coverage(all_recs, all_items),
    }
    return metrics, all_recs