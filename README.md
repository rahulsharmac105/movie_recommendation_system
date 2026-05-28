# MovieLens Recommendation System

ENGN/COMP8535 Group Research Project — Collaborative Filtering on MovieLens-100K

## Overview

This project implements and compares five collaborative filtering algorithms on the
MovieLens-100K dataset (943 users, 1682 movies, 100,000 ratings). All methods are
evaluated with 5-fold cross-validation and reported with RMSE and MAE.

| Algorithm         | RMSE   | MAE    | Notes                              |
|-------------------|--------|--------|------------------------------------|
| KNNBaseline (item)| 0.9153 | 0.7180 | Best overall; ALS biases           |
| SVD++             | 0.9171 | 0.7195 | Implicit feedback extension        |
| Funk-SVD          | 0.9348 | 0.7372 | SGD matrix factorisation, k=20     |
| NMF               | 0.9675 | 0.7522 | Non-negative factorisation, k=20   |
| PLSA              | 1.0072 | 0.7917 | EM algorithm, K=15 latent aspects  |

---

## Repository Structure

```
Movie_recommendation/
├── data/
│   ├── raw/                   # Original MovieLens-100K files (u.data, u.item, u.user)
│   └── processed/             # Generated pkl / csv artefacts (auto-created)
├── notebooks/
│   ├── 01_data_exploration.ipynb       # EDA: rating distribution, sparsity, user/item stats
│   ├── 02_preprocessing.ipynb          # Train/test split, user-movie matrix construction
│   ├── 03_svd_implementation.ipynb     # Naive scipy SVD baseline (pedagogical reference)
│   ├── 04_nmf_implementation.ipynb     # Naive sklearn NMF baseline (pedagogical reference)
│   ├── 05_comparison.ipynb             # 5-method comparison; generates comparison figures
│   ├── 06_visualization.ipynb          # 2D movie projection (PCA / MDS / K-means)
│   ├── 07_svdpp_knn_extension.ipynb    # SVD++ and KNNBaseline via Surprise library
│   └── 08_plsa_implementation.ipynb    # PLSA with EM algorithm; K-aspect sweep
├── src/
│   ├── data_loader.py          # Load u.data / u.item / u.user into DataFrames
│   ├── preprocessing.py        # User-movie matrix, train/test split helpers
│   ├── evaluation.py           # RMSE, MAE, coverage calculation
│   ├── visualization.py        # Plotting utilities (rating dist, model comparison)
│   └── models/
│       ├── surprise_models.py  # PRIMARY: SurpriseModel wrapper (SVD, SVD++, NMF, KNN)
│       ├── plsa_model.py       # PLSA implementation (pure NumPy, vectorised EM)
│       ├── svd_model.py        # DEPRECATED — naive scipy SVD; see surprise_models.py
│       └── nmf_model.py        # DEPRECATED — naive sklearn NMF; see surprise_models.py
├── results/
│   ├── figures/                # All generated plots (.png)
│   ├── models/                 # Saved trained models (.pkl)
│   └── metrics/                # Per-algorithm JSON results + summary CSVs
├── report/
│   ├── COMP8535_Final_Report.tex
│   └── figures/                # Figures referenced in the LaTeX report
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Recommended environment (fully tested)

`scikit-surprise` requires a C compiler and works most reliably under
**Python 3.10 or 3.11**.  The easiest cross-platform install is via conda:

```bash
conda create -n recsys python=3.10
conda activate recsys
conda install -c conda-forge scikit-surprise numpy pandas scikit-learn scipy matplotlib seaborn jupyter
```

**Windows / Python 3.12 note:** `pip install scikit-surprise` requires
Microsoft Visual C++ Build Tools 14.0+.  If you see a compiler error,
use the conda route above or install the build tools from
<https://visualstudio.microsoft.com/visual-cpp-build-tools/>.

Alternatively, install from `requirements.txt` in a Python 3.10/3.11 venv:

```bash
pip install -r requirements.txt
```

Key packages: `scikit-surprise==1.1.4`, `numpy`, `pandas`, `scikit-learn`,
`scipy`, `matplotlib`, `seaborn`, `jupyter`.

### 2. Ensure dataset files are in place

The MovieLens-100K files should be in `data/raw/`:

```
data/raw/u.data    # 100,000 ratings (tab-separated: user, item, rating, timestamp)
data/raw/u.item    # Movie metadata (pipe-separated)
data/raw/u.user    # User demographics (pipe-separated)
```

---

## One-Click Reproduction

To regenerate all results and figures from scratch without opening Jupyter:

```bash
python run_experiments.py
```

This script runs every model (including baseline), saves per-algorithm JSON files
to `results/metrics/`, writes `comparison_all5.csv`, and produces
`results/figures/comparison.png`.

## Running the Notebooks

Run notebooks **in order**. Each notebook saves artefacts consumed by later ones.

```bash
jupyter notebook
```

| # | Notebook | Purpose | Saves |
|---|----------|---------|-------|
| 01 | `01_data_exploration.ipynb` | EDA and dataset statistics | figures |
| 02 | `02_preprocessing.ipynb` | Train/test split | `data/processed/train_test_split.pkl` |
| 03 | `03_svd_implementation.ipynb` | Naive SVD baseline | `results/metrics/svd_results.json` |
| 04 | `04_nmf_implementation.ipynb` | Naive NMF baseline | `results/metrics/nmf_results.json` |
| 05 | `05_comparison.ipynb` | Full 5-method comparison | `results/metrics/comparison_all5.csv`, `results/figures/comparison.png` |
| 06 | `06_visualization.ipynb` | 2D movie embedding plot | figures |
| 07 | `07_svdpp_knn_extension.ipynb` | SVD++ and KNNBaseline (Surprise) | `results/metrics/svdpp_results.json`, `results/metrics/knn_results.json` |
| 08 | `08_plsa_implementation.ipynb` | PLSA with EM | `results/metrics/plsa_results.json` |

> **Note on notebooks 03 & 04:** These use a naive full-matrix decomposition
> (scipy SVD / sklearn NMF) as a pedagogical baseline to illustrate why sparse-aware
> methods are needed. The production-quality CF implementations used in the final
> report are in `src/models/surprise_models.py` (Surprise library).

---

## Using the Source Modules Directly

```python
from src.models.surprise_models import SurpriseModel, run_all_algorithms

# Cross-validate a single model
model = SurpriseModel('SVD', n_factors=20)
results = model.cross_validate('data/raw/u.data', cv=5)
print(f"RMSE: {results['rmse']:.4f}")

# Run all algorithms and get a ranked summary DataFrame
df = run_all_algorithms('data/raw/u.data', cv=5)
print(df)

# PLSA  (returns a dict, not a tuple)
from src.models.plsa_model import PLSA, plsa_cross_validate
res = plsa_cross_validate('data/raw/u.data', n_aspects=15, cv=5)
print(f"PLSA RMSE: {res['rmse']:.4f}  MAE: {res['mae']:.4f}")
```

---

## Results Summary

All results stored in `results/metrics/`. Key files:

- `comparison_all5.csv` — ranked 5-method comparison (RMSE, MAE, fit time)
- `svd_surprise_results.json` / `nmf_surprise_results.json` — Surprise-based MF results
- `svdpp_results.json` — SVD++ 5-fold results
- `knn_results.json` — KNNBaseline item-based results
- `plsa_results.json` — PLSA results (K=15)

---

## Reproducibility Notes

- **PLSA** 5-fold CV uses `numpy.random.RandomState(42)` for fold shuffling and EM
  initialisation — fully deterministic on any Python version.
- **Surprise-based models** (SVD, NMF, SVD++, KNNBaseline) use an explicit
  `KFold(n_splits=5, random_state=42, shuffle=True)` splitter and
  `random_state=42` passed to each matrix-factorisation algorithm constructor —
  results should be identical across runs on the same Surprise version.
- Rating scale: 1–5 (MovieLens-100K integers).
- Final reported results come from `surprise_models.py` and `plsa_model.py`.
  The deprecated `svd_model.py` and `nmf_model.py` files contain naive dense-matrix
  baselines kept for pedagogical reference only — do **not** use them for reported
  metrics.
- Figures are automatically saved to `results/figures/`.
