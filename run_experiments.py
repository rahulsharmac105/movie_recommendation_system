"""
run_experiments.py
==================
One-click reproducible experiment runner for the COMP8535 Movie Recommendation project.

Runs all models on MovieLens-100K with a fixed random seed and 5-fold CV,
saves per-algorithm JSON results, writes comparison_all5.csv, and produces
the master comparison figure.

Usage:
    python run_experiments.py                    # uses data/raw/u.data by default
    python run_experiments.py data/raw/u.data    # explicit path

Output:
    results/metrics/baseline_results.json
    results/metrics/svd_surprise_results.json
    results/metrics/nmf_surprise_results.json
    results/metrics/svdpp_results.json
    results/metrics/knn_results.json
    results/metrics/plsa_results.json
    results/metrics/comparison_all5.csv
    results/figures/comparison.png
"""

import sys
import os
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # headless rendering — no display required
import matplotlib.pyplot as plt

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH   = sys.argv[1] if len(sys.argv) > 1 else 'data/raw/u.data'
RESULTS_DIR = Path('results/metrics')
FIGURES_DIR = Path('results/figures')
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CV_FOLDS     = 5
RANDOM_STATE = 42

print("=" * 60)
print("  COMP8535 Movie Recommendation — Experiment Runner")
print(f"  Data   : {DATA_PATH}")
print(f"  CV     : {CV_FOLDS}-fold  |  seed : {RANDOM_STATE}")
print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: persist a result dict as JSON (strip non-serialisable fields)
# ─────────────────────────────────────────────────────────────────────────────
def save_json(result: dict, path: Path):
    saveable = {k: v for k, v in result.items() if k != 'cv_results'}
    path.write_text(json.dumps(saveable, indent=2))
    print(f"  Saved -> {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Simple baselines (pure NumPy — no Surprise dependency)
# ─────────────────────────────────────────────────────────────────────────────
def run_numpy_baselines(data_path: str) -> dict:
    """
    Run GlobalMean, UserMean, and ItemMean predictors using 5-fold CV.
    These act as sanity-check lower bounds: any CF method should beat them.
    """
    print("\n[1/6] Running simple baselines (GlobalMean / UserMean / ItemMean)...")

    df = pd.read_csv(data_path, sep='\t',
                     names=['user_id', 'item_id', 'rating', 'timestamp'])
    df = df[['user_id', 'item_id', 'rating']].copy()
    N  = len(df)

    rng     = np.random.RandomState(RANDOM_STATE)
    indices = rng.permutation(N)
    folds   = np.array_split(indices, CV_FOLDS)

    results = {name: {'rmse': [], 'mae': []}
               for name in ('GlobalMean', 'UserMean', 'ItemMean')}

    for fold_idx in range(CV_FOLDS):
        test_idx  = folds[fold_idx]
        train_idx = np.concatenate([folds[j] for j in range(CV_FOLDS)
                                    if j != fold_idx])
        train = df.iloc[train_idx]
        test  = df.iloc[test_idx]

        global_mean = train['rating'].mean()
        user_mean   = train.groupby('user_id')['rating'].mean()
        item_mean   = train.groupby('item_id')['rating'].mean()

        for name in ('GlobalMean', 'UserMean', 'ItemMean'):
            preds = []
            for _, row in test.iterrows():
                if name == 'GlobalMean':
                    p = global_mean
                elif name == 'UserMean':
                    p = user_mean.get(row['user_id'], global_mean)
                else:
                    p = item_mean.get(row['item_id'], global_mean)
                preds.append(np.clip(p, 1, 5))
            preds  = np.array(preds)
            trues  = test['rating'].values
            results[name]['rmse'].append(float(np.sqrt(np.mean((preds - trues) ** 2))))
            results[name]['mae'].append(float(np.mean(np.abs(preds - trues))))

    summary = {}
    for name in results:
        rmses = results[name]['rmse']
        maes  = results[name]['mae']
        summary[name] = {
            'algorithm': name, 'rmse': float(np.mean(rmses)),
            'rmse_std': float(np.std(rmses)), 'mae': float(np.mean(maes)),
            'mae_std': float(np.std(maes)), 'fit_time': 0.0, 'cv_folds': CV_FOLDS,
        }
        print(f"  {name:12s}  RMSE={summary[name]['rmse']:.4f} "
              f"±{summary[name]['rmse_std']:.4f}  MAE={summary[name]['mae']:.4f}")

    save_json(summary['GlobalMean'], RESULTS_DIR / 'baseline_global_mean.json')
    save_json(summary['UserMean'],   RESULTS_DIR / 'baseline_user_mean.json')
    save_json(summary['ItemMean'],   RESULTS_DIR / 'baseline_item_mean.json')
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Surprise-based models
# ─────────────────────────────────────────────────────────────────────────────
def run_surprise_models(data_path: str) -> dict:
    """Run SVD, NMF, SVD++, KNNBaseline, BaselineOnly via Surprise library."""
    try:
        from src.models.surprise_models import SurpriseModel
    except ImportError as e:
        print(f"\n[SKIP] Could not import surprise_models: {e}")
        print("  Install scikit-surprise (Python 3.10/3.11 recommended):")
        print("  conda install -c conda-forge scikit-surprise")
        return {}

    configs = [
        ('SVD',              {'n_factors': 20, 'random_state': RANDOM_STATE},
         'svd_surprise_results.json'),
        ('NMF',              {'n_factors': 20, 'random_state': RANDOM_STATE},
         'nmf_surprise_results.json'),
        ('SVDpp',            {'n_factors': 20, 'random_state': RANDOM_STATE},
         'svdpp_results.json'),
        ('KNNBaseline_item', {},
         'knn_results.json'),
        ('BaselineOnly',     {},
         'baseline_surprise_results.json'),
    ]

    results = {}
    for algo_name, params, fname in configs:
        step = len(results) + 2
        print(f"\n[{step}/6] Running {algo_name}...")
        try:
            model = SurpriseModel(algo_name, **params)
            res   = model.cross_validate(data_path, cv=CV_FOLDS,
                                         random_state=RANDOM_STATE, verbose=True)
            results[algo_name] = res
            save_json(res, RESULTS_DIR / fname)
        except Exception as exc:
            print(f"  ERROR running {algo_name}: {exc}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 3.  PLSA
# ─────────────────────────────────────────────────────────────────────────────
def run_plsa(data_path: str) -> dict:
    """Run PLSA with K=15 via the custom NumPy EM implementation."""
    print(f"\n[6/6] Running PLSA (K=15)...")
    try:
        from src.models.plsa_model import plsa_cross_validate
        res = plsa_cross_validate(data_path, n_aspects=15, cv=CV_FOLDS, verbose=True)
        save_json(res, RESULTS_DIR / 'plsa_results.json')
        return {'PLSA': res}
    except Exception as exc:
        print(f"  ERROR running PLSA: {exc}")
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Build master comparison table + figure
# ─────────────────────────────────────────────────────────────────────────────
def build_comparison(baseline_res: dict, surprise_res: dict, plsa_res: dict):
    """Assemble all results into comparison_all5.csv and comparison figure."""

    # Canonical display order — all five reported methods plus baselines
    entry_specs = [
        # (display_name,  family,                 source_key,     source_dict)
        ('GlobalMean',         'Simple baseline',        'GlobalMean',         baseline_res),
        ('UserMean',           'Simple baseline',        'UserMean',           baseline_res),
        ('ItemMean',           'Simple baseline',        'ItemMean',           baseline_res),
        ('BaselineOnly',       'Bias baseline (ALS)',    'BaselineOnly',       surprise_res),
        ('KNNBaseline (item)', 'Memory-based CF',        'KNNBaseline_item',   surprise_res),
        ('SVD++',              'Implicit-feedback MF',   'SVDpp',              surprise_res),
        ('SVD (Funk-SVD)',     'Matrix factorisation',   'SVD',                surprise_res),
        ('NMF',                'Non-negative MF',        'NMF',                surprise_res),
        ('PLSA (K=15)',        'Probabilistic generative','PLSA',              plsa_res),
    ]

    rows = []
    for display, family, key, source in entry_specs:
        if key not in source:
            continue
        r = source[key]
        rows.append({
            'Method':       display,
            'Family':       family,
            'RMSE':         round(r['rmse'],       4),
            'RMSE_std':     round(r.get('rmse_std', 0.0), 4),
            'MAE':          round(r['mae'],        4),
            'MAE_std':      round(r.get('mae_std', 0.0),  4),
            'Fit_Time_s':   round(r.get('fit_time', 0.0), 3),
            'CV_Folds':     r.get('cv_folds', CV_FOLDS),
        })

    if not rows:
        print("\n[WARNING] No results available for comparison table.")
        return

    df = pd.DataFrame(rows).sort_values('RMSE').reset_index(drop=True)
    csv_path = RESULTS_DIR / 'comparison_all5.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nComparison table saved -> {csv_path}")
    print(df[['Method', 'RMSE', 'RMSE_std', 'MAE', 'Fit_Time_s']].to_string(index=False))

    # ── five-model figure (only the five reported models, not baselines) ─────
    five_models = ['KNNBaseline (item)', 'SVD++', 'SVD (Funk-SVD)', 'NMF', 'PLSA (K=15)']
    df5 = df[df['Method'].isin(five_models)].copy()

    if df5.empty:
        print("\n[INFO] Not enough models present to generate comparison figure.")
        return

    df5 = df5.set_index('Method').reindex(five_models).reset_index()

    colors    = ['#2E75B6', '#1F4E79', '#70AD47', '#ED7D31', '#C55A11']
    ec_colors = ['gold'] + ['white'] * 4
    lw_vals   = [2.5]   + [0.8]    * 4

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f'Five CF Methods: {CV_FOLDS}-Fold CV on MovieLens-100K  (lower RMSE/MAE is better)',
        fontsize=13, fontweight='bold', y=1.02
    )

    for ax, col, err_col, ylabel, title in [
        (axes[0], 'RMSE',      'RMSE_std',  'RMSE',         'RMSE Comparison'),
        (axes[1], 'MAE',       'MAE_std',   'MAE',          'MAE Comparison'),
        (axes[2], 'Fit_Time_s', None,       'Fit Time (s)', 'Training Time per Fold'),
    ]:
        vals   = df5[col].tolist()
        labels = df5['Method'].tolist()
        bars   = ax.bar(range(len(labels)), vals,
                        color=colors, edgecolor=ec_colors,
                        linewidth=lw_vals, alpha=0.87)
        if err_col and err_col in df5.columns:
            ax.errorbar(range(len(labels)), vals, yerr=df5[err_col].tolist(),
                        fmt='none', ecolor='#333', capsize=4,
                        capthick=1.2, elinewidth=1.2)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=9, rotation=15, ha='right')
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)
        offset = max(vals) * 0.012
        for bar, val in zip(bars, vals):
            fmt = f'{val:.4f}' if ylabel != 'Fit Time (s)' else f'{val:.2f}s'
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + offset,
                    fmt, ha='center', va='bottom', fontsize=8)
        ax.set_ylim(0, max(vals) * 1.18)

    plt.tight_layout()
    fig_path = FIGURES_DIR / 'comparison.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Comparison figure saved -> {fig_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    if not Path(DATA_PATH).exists():
        sys.exit(f"ERROR: data file not found at '{DATA_PATH}'")

    t_start = time.time()

    baseline_res = run_numpy_baselines(DATA_PATH)
    surprise_res = run_surprise_models(DATA_PATH)
    plsa_res     = run_plsa(DATA_PATH)

    build_comparison(baseline_res, surprise_res, plsa_res)

    elapsed = time.time() - t_start
    print(f"\nAll experiments complete in {elapsed:.1f}s")
    print(f"Results in  : {RESULTS_DIR.resolve()}")
    print(f"Figures in  : {FIGURES_DIR.resolve()}")
