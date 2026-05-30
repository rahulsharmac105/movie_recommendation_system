"""
Confidence-Adaptive Hybrid Recommender.

Combines several base recommenders with per-(user,item) weights:

    hybrid(u, i) = sum_m  weight_m(u, i) * prediction_m(u, i)

    weight_m(u, i) = raw_m(u, i) / sum_j raw_j(u, i)
    raw_m(u, i)    = global_reliability_m * local_confidence_m(u, i)

* global_reliability_m comes from validation RMSE inside the training fold:
      global_reliability_m = exp(-gamma * validation_rmse_m)
* local_confidence_m(u, i) is model-specific and built from training support
  (user / item rating counts) and, where available, model internals
  (e.g. KNN actual_k, PLSA posterior entropy).

All weights are non-negative and sum to 1. Final prediction clipped to [1, 5].

The class is deliberately framework-agnostic: each base model is registered as
a plain prediction function predict_fn(user_id, item_id) -> float, so Surprise
models, the PLSA model, and a GlobalMean fallback can all be combined.
"""

import numpy as np


class ConfidenceAdaptiveHybridRecommender:
    def __init__(self, gamma=1.0, global_mean=3.5, rating_range=(1, 5)):
        self.gamma = gamma
        self.global_mean = global_mean
        self.lo, self.hi = rating_range

        self._models = {}            # name -> dict(predict_fn, conf_fn, reliability)
        self.user_conf = {}          # user_id -> [0,1]
        self.item_conf = {}          # item_id -> [0,1]
        self._weight_log = []        # list of (sparsity_proxy, {name: weight})

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def fit_support(self, train_df):
        """Compute user/item support confidence from the training fold."""
        user_count = train_df.groupby("user_id").size().to_dict()
        item_count = train_df.groupby("item_id").size().to_dict()

        max_u = max(user_count.values()) if user_count else 1
        max_i = max(item_count.values()) if item_count else 1
        log_max_u = np.log1p(max_u)
        log_max_i = np.log1p(max_i)

        self.user_conf = {
            u: (np.log1p(c) / log_max_u if log_max_u > 0 else 0.0)
            for u, c in user_count.items()
        }
        self.item_conf = {
            i: (np.log1p(c) / log_max_i if log_max_i > 0 else 0.0)
            for i, c in item_count.items()
        }
        self._user_count = user_count
        self._item_count = item_count
        return self

    def set_global_reliability(self, validation_rmse):
        """validation_rmse : {model_name -> rmse on inner validation set}."""
        for name, rmse_val in validation_rmse.items():
            if name in self._models:
                self._models[name]["reliability"] = float(
                    np.exp(-self.gamma * rmse_val)
                )
        return self

    def register_model(self, name, predict_fn, conf_type="mean",
                       weight_split=(0.5, 0.5), conf_fn=None, reliability=1.0):
        """
        name        : model label.
        predict_fn  : f(user_id, item_id) -> predicted rating.
        conf_type   : 'mean' | 'item' | 'globalmean' | 'custom'.
        weight_split: (w_user, w_item) used when conf_type == 'mean'.
        conf_fn     : optional f(user_id, item_id) -> local confidence in [0,1];
                      overrides conf_type (use for KNN actual_k or PLSA entropy).
        reliability : initial global reliability (overwritten by
                      set_global_reliability).
        """
        self._models[name] = {
            "predict_fn": predict_fn,
            "conf_type": conf_type,
            "weight_split": weight_split,
            "conf_fn": conf_fn,
            "reliability": float(reliability),
        }
        return self

    # ------------------------------------------------------------------ #
    # Confidence
    # ------------------------------------------------------------------ #
    def _u(self, u):
        return self.user_conf.get(u, 0.0)

    def _i(self, i):
        return self.item_conf.get(i, 0.0)

    def _local_confidence(self, model, u, i):
        if model["conf_fn"] is not None:
            c = model["conf_fn"](u, i)
            return float(np.clip(c, 0.0, 1.0))

        ct = model["conf_type"]
        if ct == "item":
            return self._i(i)
        if ct == "globalmean":
            # GlobalMean is most useful exactly where support is weakest
            return 1.0 - max(self._u(u), self._i(i))
        # default 'mean'
        wu, wi = model["weight_split"]
        return wu * self._u(u) + wi * self._i(i)

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict_with_weights(self, u, i):
        names = list(self._models.keys())
        preds, raws = {}, {}
        for name in names:
            m = self._models[name]
            try:
                p = float(m["predict_fn"](u, i))
            except Exception:
                p = self.global_mean
            if not np.isfinite(p):
                p = self.global_mean
            conf = self._local_confidence(m, u, i)
            preds[name] = p
            raws[name] = max(m["reliability"] * conf, 0.0)

        total = sum(raws.values())
        if total <= 0:
            # everything had zero confidence -> uniform fallback
            w = {n: 1.0 / len(names) for n in names}
        else:
            w = {n: raws[n] / total for n in names}

        pred = sum(w[n] * preds[n] for n in names)
        pred = float(np.clip(pred, self.lo, self.hi))
        return pred, w

    def predict(self, u, i):
        return self.predict_with_weights(u, i)[0]

    # ------------------------------------------------------------------ #
    # Diagnostics
    # ------------------------------------------------------------------ #
    def log_weights(self, u, i):
        """Record weights with a sparsity proxy for the weight-vs-sparsity plot."""
        _, w = self.predict_with_weights(u, i)
        sparsity_proxy = min(self._u(u), self._i(i))  # low => sparse u/i
        self._weight_log.append((sparsity_proxy, w))
        return w

    def average_weights(self):
        if not self._weight_log:
            return {}
        names = list(self._models.keys())
        acc = {n: 0.0 for n in names}
        for _, w in self._weight_log:
            for n in names:
                acc[n] += w.get(n, 0.0)
        n = len(self._weight_log)
        return {k: v / n for k, v in acc.items()}
