# Research Notebooks

Reproducible Jupyter notebooks built from the exact same JavaScript simulation engine
([`src/model.js`](../src/model.js)) and offline ML models that run in the Flock browser app.

| Notebook | Source script | What it covers |
| --- | --- | --- |
| [`01_eda_and_theory.ipynb`](01_eda_and_theory.ipynb) | [`src/01_eda_and_theory.py`](src/01_eda_and_theory.py) | Encounter balance, strategy & trait evolution, 5×5 matchup heatmaps, and ecological Flock vs. classical Hawk–Dove ESS (`V/C`) |
| [`02_encounter_classification.ipynb`](02_encounter_classification.ipynb) | [`src/02_encounter_classification.py`](src/02_encounter_classification.py) | Leakage-free 3-class outcome classification: from-scratch NumPy `LogReg OvR` & `k-NN` vs. `sklearn` `DecisionTree` & `SVM`, grouped 5-fold CV, confusion matrix, ROC-AUC, learning curve |
| [`03_payoff_regression.ipynb`](03_payoff_regression.ipynb) | [`src/03_payoff_regression.py`](src/03_payoff_regression.py) | First-arrival payoff regression: from-scratch NumPy `LinearRegression`, `Ridge`, `Lasso` parity vs. `sklearn`, validation & learning curves, deterministic vs. fight noise-floor decomposition |
| [`04_dominance_and_trajectories.ipynb`](04_dominance_and_trajectories.ipynb) | [`src/04_dominance_and_trajectories.py`](src/04_dominance_and_trajectories.py) | Live evaluation & Python↔JS parity (`< 1e-10`) of the shipped 64-feature `MLP + HistGBM` ensemble, reliability diagram, shortlist coverage, feature-group ablation, plus 20-day trajectory clustering (`PCA`, `K-Means++`, `DBSCAN`) |

## Rebuilding notebooks

Notebooks are generated artifacts built from `# %%`-delimited scripts in [`notebooks/src/`](src/).
Edit the `.py` sources rather than hand-editing `.ipynb` files, then rebuild and execute:

```sh
uv venv --python 3.12 .venv
uv pip install -r ml/requirements-lab.txt
.venv/bin/python ml/lab.py notebooks
```

Pass `--refresh-data` to regenerate synthetic datasets from `src/model.js` before executing, or
pass one or more notebook names (e.g. `.venv/bin/python ml/lab.py notebooks 01_eda_and_theory`).
