# Machine learning in Flock

Start with the [long-horizon dominance experiment](DOMINANCE.md) for the 80–200 day forecast, training recipe and evaluation. This page describes the [short-run models](../src/trained.js), the [from-scratch NumPy ML library](scratch/), the [lab CLI](lab.py), and the [reproducible research notebooks](../notebooks/README.md). Browser inference is local and deterministic: no training data, Python interpreter or server is needed to run the app.

## Lab CLI, from-scratch NumPy library and notebooks

Install the core training dependencies (`requirements.txt`) or the full lab stack including matplotlib and Jupyter execution (`requirements-lab.txt`) with [uv](https://docs.astral.sh/uv/):

```sh
uv venv --python 3.12 .venv
uv pip install -r ml/requirements-lab.txt

.venv/bin/python ml/lab.py test         # NumPy parity tests + trainer tests + JS engine tests
.venv/bin/python ml/lab.py verify       # Model SHA-256 + live Python <-> JS parity (< 1e-10)
.venv/bin/python ml/lab.py benchmark    # From-scratch NumPy vs. scikit-learn across all 4 tasks
.venv/bin/python ml/lab.py notebooks    # Rebuild & execute all 4 notebooks on live Flock worlds
.venv/bin/python ml/lab.py train-short  # Retrain the 20-day browser models (src/trained.js)
.venv/bin/python ml/lab.py train-long   # Retrain the 64-feature dominance ensemble (src/long-model.js)
```

### From-scratch NumPy modules

Alongside the custom NumPy `MLP + HistGBM` trainer in [`ensemble.py`](ensemble.py), [`ml/scratch/`](scratch/) provides standalone NumPy implementations verified against `scikit-learn` by [`test_scratch.py`](test_scratch.py):

- [`scratch/linear.py`](scratch/linear.py) — `LinearRegression` (OLS), closed-form `Ridge`, coordinate-descent `Lasso`, and `LogisticRegressionOvR`
- [`scratch/neighbors.py`](scratch/neighbors.py) — chunked Euclidean `KNNClassifier` and `KNNRegressor`
- [`scratch/unsupervised.py`](scratch/unsupervised.py) — thin-SVD `PCA` and Lloyd `KMeans` with `k-means++` initialization
- [`scratch/metrics.py`](scratch/metrics.py) — accuracy, confusion matrix, macro/weighted F1, OvR ROC-AUC (with exact tie ranking), RMSE, MAE, R², Brier score, ECE, inertia, and silhouette
- [`scratch/cv.py`](scratch/cv.py) & [`scratch/preprocessing.py`](scratch/preprocessing.py) — `StandardScaler`, world-grouped train/test split, grouped k-fold CV, learning curves, and validation curves

### Research notebooks

Four reproducible Jupyter notebooks in [`notebooks/`](../notebooks/README.md) (built from `# %%` scripts in `notebooks/src/` via [`notebooks/build.py`](../notebooks/build.py)) analyze fresh worlds exported directly from `src/model.js` by [`export_research.cjs`](export_research.cjs).

## Development dependencies and short-run training

Use Node.js 20+ and Python 3.12. Run from the repository root with [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12 .venv
uv pip install -r ml/requirements.txt
.venv/bin/python ml/train.py
.venv/bin/python ml/benchmarks.py
npm test
npm run build
```

[Training](train.py) calls [the generator](generate.cjs), which runs the same JavaScript engine as the viewer. Temporary data stays in the ignored local cache. Training also calls [the parity check](check.cjs) before writing the browser export and [metrics](metrics.json). It compares every held-out probability and energy estimate within 1e-8 and checks exact cluster labels. Small differences in refits are possible across numerical libraries and platforms.

## Short-run data and evaluation

The generator creates 5,000 independent 20-day worlds. The first 4,000 are for training. The last 1,000 are held out by world ID before extracting train and test arrays. Each world has its own seed. The seed and run ID are never features. At most one contested patch per day per world is sampled.

Initial populations range from 1 to 160 and daily resources from 1 to 60. V ranges from 1 to 4, C from 1.5 to 6. Half the worlds enable all strategies. The others draw a nonempty subset uniformly from 31 possibilities. Equal and random shares are equally likely. The simulator allows larger worlds, where forecasts are extrapolations.

| Task | Model | Held-out sample | Result |
| --- | --- | ---: | --- |
| First wins, second wins or share | Decision tree | 19,911 encounters | 87.93% accuracy |
| First visitor's gross energy change | Ridge | 19,911 encounters | MAE 0.768, RMSE 1.594, R² 0.441 |
| Day-20 leader from setup | MLP and gradient boosting | 891 worlds | 60.27% accuracy, Brier 0.475 |
| Day-20 leader from setup and day 5 | MLP and gradient boosting | 891 worlds | 69.02% accuracy, Brier 0.380 |
| Trajectory assignment | K-means, four clusters | 1,000 paths | Silhouette 0.372 |

### Encounters

The first two visitors are ordered by arrival time. The decision tree receives their strategy indices, relative size and size comparison. It has no access to actions, realized gains or outcome. The lab selects the first contested patch in route insertion order for inspection. The evaluation samples a random contested patch, so the two encounter distributions may differ.

Ridge estimates the first bird's expected change before upkeep. At this stage the strategy decisions are available. Features encode the shared resource value, an uncontested claim, and the value and cost weighted by size-based fight odds. A realized random fight can differ sharply from its expected change. Neither predictor drives the simulation.

### Day-20 leader

The target is the most numerous strategy on day 20. Training and evaluation exclude ties, extinct worlds and single-strategy setups. Each model averages probabilities from a neural network and a boosted tree ensemble, then removes disabled strategies and normalizes. The scores are estimates conditional on a unique winner. No separate calibration is applied.

The starting model sees the strategy mask, realized starting shares, log population, log resources, log crowding, V and C. The second model adds only the day-5 shares and log population plus one. The viewer can reconstruct both forecasts from recorded censuses without advancing time.

Choosing the most numerous current strategy, breaking ties in strategy order, scores 42.76% at setup and 68.35% at day 5. The day-5 model beats that simple comparison by less than one percentage point on this sample. The benchmark gives no guarantee on other distributions.

### Trajectories

At days 0, 5, 10, 15 and 20 the model measures the largest share, the sum of squared shares and log population change relative to setup with a one-bird offset. K-means uses standardized features. The lab shows the nearest group's mean leading shares alongside this run. This is a retrospective description, available only after 20 days.

[Optional comparisons](benchmarks.py) use a separate 3,200/800 split within the training partition. They include linear, Ridge and Lasso regression, one-vs-rest logistic regression, k-nearest neighbors, linear and RBF support vector machines, PCA and DBSCAN. The optional encounter classifiers train on a fixed sample of up to 5,000 rows. These comparisons do not rewrite the browser models.
