# MovieLens Recommendation System

ENGN/COMP8535 Group Research Project - Movie Recommendation via SVD and NMF

## Dataset
MovieLens-100K (943 users, 1682 movies, 100,000 ratings)

## Project Structure
- `data/`: Dataset files
  - `raw/`: Original MovieLens-100K files (place your dataset here)
  - `processed/`: Generated processed data
- `notebooks/`: Jupyter notebooks for development
- `src/`: Reusable Python modules
- `scripts/`: Standalone scripts
- `results/`: Outputs (figures, models, metrics)
- `report/`: Final report files

## Setup Instructions

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Place dataset:**
   - Copy all files from `ml-100k` folder
   - Paste into `data/raw/` directory

3. **Run exploration:**
   ```bash
   jupyter notebook notebooks/01_data_exploration.ipynb
   ```

## Workflow

1. Data Exploration (`notebooks/01_data_exploration.ipynb`)
2. SVD Implementation (`notebooks/02_svd_implementation.ipynb`)
3. NMF Implementation (`notebooks/03_nmf_implementation.ipynb`)
4. Visualization (`notebooks/04_visualization.ipynb`)
5. Final comparison and report writing

## Team Members
- [Name 1] - [Uni ID]
- [Name 2] - [Uni ID]
- [Name 3] - [Uni ID]

## Notes
- All figures are saved in `results/figures/`
- Trained models are saved in `results/models/`
- Performance metrics are saved in `results/metrics/`

i
## Setup Instructions

1. **Install dependencies:**
```bash
   pip install -r requirements.txt
```

2. **Place dataset:**
   - Copy all files from `ml-100k` folder
   - Paste into `data/raw/` directory

3. **Run exploration:**
```bash
   jupyter notebook notebooks/01_data_exploration.ipynb
```

## Workflow

### Phase 1: Data Exploration
- Work in `notebooks/01_data_exploration.ipynb`
- Understand dataset structure, sparsity, rating distribution
- Save figures to `results/figures/`

### Phase 2: Model Development
- Implement SVD in `notebooks/02_svd_implementation.ipynb`
- Implement NMF in `notebooks/03_nmf_implementation.ipynb`
- Move working code to `src/models/` for reuse

### Phase 3: Visualization (Part 2)
- Create 2D movie visualization in `notebooks/04_visualization.ipynb`
- Use PCA/MDS/K-means to project 100 movies
- Show genre clustering

### Phase 4: Final Scripts & Report
- Create clean scripts in `scripts/` for final runs
- Save all results to `results/`
- Copy best figures to `report/figures/`
- Write final report

## Team Members
- [Name 1] - [Uni ID]
- [Name 2] - [Uni ID]
- [Name 3] - [Uni ID]

## Key Files Description

### Source Code (`src/`)
- **data_loader.py**: Load u.data, u.item, u.user files
- **preprocessing.py**: Create user-movie matrix, train/test split
- **evaluation.py**: Calculate RMSE, MAE, coverage
- **visualization.py**: Plot rating distributions, model comparisons
- **models/svd_model.py**: SVD recommender class
- **models/nmf_model.py**: NMF recommender class

### Results (`results/`)
- **figures/**: All generated plots and visualizations
- **models/**: Saved trained models (.pkl files)
- **metrics/**: Performance metrics (.json, .csv files)

## Notes
- Dataset must be in `data/raw/` before running any code
- All figures automatically saved to `results/figures/`
- Trained models saved to `results/models/`
- Final report figures copied to `report/figures/`