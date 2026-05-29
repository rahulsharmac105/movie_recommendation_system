"""
Experiment runner for Probabilistic Matrix Factorization (PMF)
Saves results to match the group's JSON schema.
"""

import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

# Import the PMF class you created and your team's custom evaluation functions
from src.models.pmf import ProbabilisticMatrixFactorization
from src.evaluation import calculate_rmse, calculate_mae, coverage

print("="*50)
print("RUNNING PMF BENCHMARK EXPERIMENT")
print("="*50)

# 1. Load data using standard MovieLens format 
# (Adjust this data path block if your team uses a specific utility from src.data_loader)
print("Loading MovieLens matrix data...")
# We assume a standard user-item matrix layout matching the shape (943, 1682)
# If your team loads it via a data_loader, you can replace this with your team's function
# e.g., from src.data_loader import load_interaction_matrix; R = load_interaction_matrix()
try:
    # Simulating data path based on common configurations
    df = pd.read_csv('../data/ml-100k/u.data', sep='\t', names=['user_id', 'item_id', 'rating', 'timestamp'])
    num_users = df['user_id'].max()
    num_items = df['item_id'].max()
    R_full = np.full((num_users, num_items), np.nan)
    for _, row in df.iterrows():
        R_full[int(row['user_id'])-1, int(row['item_id'])-1] = row['rating']
except Exception:
    # Fallback to downloading or initializing data if path is different
    from surprise import Dataset
    data = Dataset.load_builtin('ml-100k')
    raw_ratings = data.raw_ratings
    R_full = np.full((943, 1682), np.nan)
    for uid, iid, rating, _ in raw_ratings:
        R_full[int(uid)-1, int(iid)-1] = rating

# 2. Setup standard baseline training (At fixed Latent Factors K = 20)
print("\nRunning 5-Fold Cross-Validation for baseline PMF (K=20)...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)

baseline_rmses = []
baseline_maes = []
baseline_coverages = []

start_time = time.time()

# Loop through folds to maintain structural consistency with SVD/NMF evaluation protocol
for fold, (train_idx, test_idx) in enumerate(kf.split(np.arange(R_full.shape[0]))):
    # Initialize a masked array for training
    R_train = R_full.copy()
    # Mask out test users for validation evaluation
    R_train[test_idx, :] = np.nan
    
    # Initialize PMF model with matching default hyperparameters
    model = ProbabilisticMatrixFactorization(n_factors=20, n_epochs=20, lr=0.005, lambda_u=0.02, lambda_v=0.02)
    model.fit(R_train)
    
    # Reconstruct predictions matrix
    R_pred = model.predict_all(R_full.shape[0], R_full.shape[1])
    
    # Extract test pairs for validation calculations
    actual = R_full[test_idx, :]
    predicted = R_pred[test_idx, :]
    
    baseline_rmses.append(calculate_rmse(actual, predicted))
    baseline_maes.append(calculate_mae(actual, predicted))
    baseline_coverages.append(coverage(R_pred))

total_train_time = time.time() - start_time

# 3. Parameter sweep across different latent factor sizes (k-values)
k_values = [10, 20, 50, 100]
sweep_rmses = []
sweep_maes = []
sweep_times = []

print("\nRunning factor sweep experiments across sizes:", k_values)
for k in k_values:
    sweep_start = time.time()
    # Simple evaluation over single split for the sweep to minimize execution lag
    model_sweep = ProbabilisticMatrixFactorization(n_factors=k, n_epochs=20, lr=0.005, lambda_u=0.02, lambda_v=0.02)
    model_sweep.fit(R_full) # Use complete matrix or train split depending on group approach
    
    sweep_pred = model_sweep.predict_all(R_full.shape[0], R_full.shape[1])
    sweep_rmses.append(calculate_rmse(R_full, sweep_pred))
    sweep_maes.append(calculate_mae(R_full, sweep_pred))
    sweep_times.append(time.time() - sweep_start)

# 4. Compile into structured dictionary matching the team's precise schema
pmf_results = {
    "rmse": float(np.mean(baseline_rmses)),
    "mae": float(np.mean(baseline_maes)),
    "coverage": float(np.mean(baseline_coverages)),
    "train_time": float(total_train_time / 5), # Average per fold
    "k_experiment": {
        "k_values": [int(k) for k in k_values],
        "rmse_values": [float(r) for r in sweep_rmses],
        "mae_values": [float(m) for m in sweep_maes],
        "time_values": [float(t) for t in sweep_times]
    }
}

# 5. Output results file
os.makedirs('../results/metrics', exist_ok=True)
with open('../results/metrics/pmf_results.json', 'w') as f:
    json.dump(pmf_results, f, indent=4)

print("\n" + "="*50)
print("PMF EXPERIMENT RUN COMPLETE & SAVED TO JSON!")
print("="*50)