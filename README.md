# Flock

A small, offline Hawk–Dove lab. Watch five strategies compete for food on an island, then follow a change in population back to a single encounter.

**[Run Flock in your browser](https://forcoss.github.io/flock/)** · **[Download the offline app](https://github.com/FORCOSS/flock/releases/latest/download/flock.html)**

From a checkout, open [index.html](index.html) directly. There is no server, dependency installation or network request. The demo starts paused on day 20. The circular arrow resets the current run to day zero.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/island.png">
  <img src="docs/preview.webp" width="800" alt="Five strategies compete for food before the ML lab compares a forecast with the result on day 100.">
</picture>

[Watch the demo](https://forcoss.github.io/flock/docs/demo.mp4) · [Day 20](docs/island.png) · [Traits](docs/traits.png) · [Forecast and outcome](docs/forecast.png)

## Machine learning lab

Open **ML lab → Dominance** for a forecast made from the starting population. Select **Run to day 100** to compare its shortlist with the observed leader over days 91–100. Change the forecast day from 80 to 200 in **Experiment**. The forecast remains fixed while the world evolves.

The top forecast was correct in **82.0% of 1,532 competitive test worlds**. With all five strategies initially present it scored 73.1%. See the [breakdown and limitations](ml/DOMINANCE.md#results-for-020).

On the opening seed, Retaliator leads on day 20. Bourgeois has the highest average share over the final ten days. Run the same example in a terminal with `npm run dominance`.

- **Dominance** uses [64 starting features and a neural network plus boosted trees](ml/DOMINANCE.md). Select **Run 25 seeds** to run a 25-seed Monte Carlo check across consecutive seeds and compare observed win percentages against the day-zero forecast.
- **Day 20** compares a separate snapshot forecast at setup and on day five. It also shows which trajectory group most resembles the first 20 days.
- **Encounter** predicts the result and the first bird's expected energy change. **Step & compare** advances the simulation and checks the prediction.

All models run offline in JavaScript. Training, from-scratch NumPy implementations, verification and reproducible notebooks live in the optional [ML lab](ml/README.md) and [notebooks](notebooks/README.md).

## Research lab, from-scratch models & notebooks

Beyond the interactive browser app, the repository includes a full offline ML research and verification suite built directly on top of Flock's JavaScript simulation engine:

- **From-scratch NumPy algorithms** ([`ml/scratch/`](ml/scratch/) & [`ml/ensemble.py`](ml/ensemble.py)): OLS, Ridge, coordinate-descent Lasso, OvR Logistic Regression, chunked k-NN, SVD PCA, k-means++, ReLU MLP, histogram gradient boosting, grouped CV and metrics — all parity-tested against `scikit-learn` in [`ml/test_scratch.py`](ml/test_scratch.py) and [`ml/test_long.py`](ml/test_long.py).
- **Four reproducible notebooks** ([`notebooks/`](notebooks/README.md)):
  1. [EDA & Classical ESS Theory](notebooks/01_eda_and_theory.ipynb) — encounter balance, trait evolution, 5×5 matchup heatmaps, and ecological Flock vs. classical `V/C` ESS.
  2. [Encounter Classification](notebooks/02_encounter_classification.ipynb) — leakage-free 3-class prediction, world-grouped CV, ROC-AUC, confusion matrix, and learning curve.
  3. [Payoff Regression](notebooks/03_payoff_regression.ipynb) — NumPy OLS/Ridge/Lasso parity, validation & learning curves, and deterministic vs. fight noise-floor decomposition.
  4. [Dominance Ensemble & Trajectory Clustering](notebooks/04_dominance_and_trajectories.ipynb) — live Python↔JS parity (`< 1e-10`), reliability diagram, shortlist coverage, feature-group ablation, plus PCA / K-Means++ / DBSCAN trajectory clustering.
- **One-command lab CLI** ([`ml/lab.py`](ml/lab.py)): train models from scratch, run parity checks, benchmark against `scikit-learn`, and rebuild all notebooks.

```sh
uv venv --python 3.12 .venv
uv pip install -r ml/requirements-lab.txt
.venv/bin/python ml/lab.py test         # Run Python parity/trainer tests + JS tests
.venv/bin/python ml/lab.py verify       # Verify model SHA-256 + live Python <-> JS parity
.venv/bin/python ml/lab.py benchmark    # Compare from-scratch NumPy vs. scikit-learn
.venv/bin/python ml/lab.py notebooks    # Rebuild & execute all 4 Jupyter notebooks
```

## Try a controlled experiment

Open **Field guide** and choose **Run with C = 1.5**. Inspect the population and export the CSV. Open the guide again and choose **Run with C = 6**. Each button replaces the current run.

Both examples start with 10 birds, all five strategies in equal numbers, four food patches per day, value 3 and seed 5. The same setup is available from the terminal with Node.js 20 or later.

```sh
node examples/experiment.cjs
```

The example writes daily counts to standard output. Here are the two day-20 rows.

| Conflict cost | Total | Dove | Hawk | Bourgeois | Retaliator | Assessor |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | 25 | 6 | 5 | 4 | 0 | 10 |
| 6 | 21 | 2 | 4 | 8 | 0 | 7 |

Change the seed and repeat both runs before inferring a trend. A single fight can change which birds reproduce. Two costs can also give identical counts when either penalty exhausts a loser's energy. Once populations diverge, the runs can consume different numbers of random draws.

## Explore the island

- **Experiment** pauses the simulation. Choose a curated **Preset** or customize 1–2,000 starting birds, 1–300 food patches, resource value V, conflict cost C and an integer seed from 0 to 4,294,967,295. Select one or more strategies and expand **Evolution settings** to adjust mutation, reproduction and traits. Use **Copy link** to share the configuration via URL parameters, and apply and restart to commit the settings.
- **Play** moves the birds to food and back, showing encounter markers at contested patches (ember clash spark for fights, mint/gold halo ring for sharing, directional wedge flash for yields). Pause mid-trip or step one complete day. Playback pauses at the selected forecast day. Resume to continue past it. Use `Space` to play/pause, `ArrowRight` or `.` to step one day, and `R` to restart the current run. Speed, camera position, strategy focus and inspection leave the random stream untouched.
- **Drag** to rotate. Use the zoom buttons or desktop scroll wheel. The house resets the camera and the expand icon hides the panel. Escape restores it.
- **Inspect** a paused bird by pointing or tapping. Select the day for the latest births, deaths, fights, up to five notable encounters and one worked example. Until the day completes, numbers refer to the last completed day.
- **Overview** shows counts and rounded shares, including newborns. Click any strategy row to focus and highlight it on the island and chart. Choose **Count**, **Share**, or **Traits** (plotting population mean Size and Speed across `[0.5, 2.0]`, plus the focused strategy's trait lines) and inspect the graph with a pointer or arrow keys. The graph shows up to 200 day intervals. CSV includes day zero, every completed day and the active parameters. Export before resetting or closing the page.

## How a day works

Birds live in a unit square projected onto the island. Trees, rocks and heights are scenery. Each day food appears at independent uniform locations. Each bird chooses the closest patch to its home. Travel time equals distance divided by speed. A lone visitor gets V. Only the earliest two arrivals play. Later visitors earn zero.

| Strategy | Decision |
| --- | --- |
| Dove | Always peaceful |
| Hawk | Always aggressive |
| Bourgeois | Aggressive as the first arrival, peaceful as the second |
| Retaliator | Starts peacefully and answers aggression with aggression |
| Assessor | Aggressive against a smaller or equally sized opponent |

Two peaceful birds each earn V/2. A single aggressor earns V and the other bird gets zero. If both fight, the winner gains V and the loser loses C. The first bird wins with probability `sizeA / (sizeA + sizeB)`.

Energy starts at 1 and accumulates. By default, daily upkeep is `0.5 × (1 + 0.15 × (size − 1) + 0.15 × (speed − 1))`. Birds at or below zero die. At the default threshold, a survivor with at least 2 energy can have one chick, or two at 3 and above. Each chick costs the parent 1 and starts with 1. If demand exceeds capacity, parents are shuffled before allocating the remaining places. Capacity is 2,000.

Founding size and speed are normal draws with mean 1 and standard deviation 0.15. Chicks inherit each trait with Gaussian noise of default standard deviation 0.1. Traits are clipped to [0.5, 2]. Chicks settle near home with standard deviation 0.02 per axis, clipped to the square. By default a chick has a 2% chance of switching to another enabled strategy, if available. Equal and seeded random starting shares use largest-remainder rounding. The random option samples Dirichlet(1,…,1) over enabled strategies.

## Development

The browser and terminal use the same [model](src/model.js). [Rendering](src/meadow.js) and [controls](src/app.js) run separately from the model. The project has no runtime packages.

```sh
npm test
npm run build
```

The build produces a portable, single-file `dist/flock.html`. The optional offline browser suite requires Playwright and installed Google Chrome. For a temporary test installation on macOS or Linux, run these commands from the repository root.

```sh
tools_dir="$(mktemp -d)"
npm install --prefix "$tools_dir" --no-save playwright
NODE_PATH="$tools_dir/node_modules" npm run test:ui
NODE_PATH="$tools_dir/node_modules" npm run test:ui -- dist/flock.html
```

Use the same Flock version, settings and seed for replay. This JavaScript implementation uses its own random stream. It does not reproduce NumPy trajectories. Bird icons separate slightly on screen to reduce overlap. More than 260 birds are drawn as dots. Shareable links encode initial configuration parameters; simulation history lives in memory until reset or page close.

## License

[MIT](LICENSE) · [Provenance](PROVENANCE.md)
