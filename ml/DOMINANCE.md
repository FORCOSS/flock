# Long-horizon dominance

A bird can lead today and lose its advantage over a longer run. The **Dominance** tab predicts the strategy with the largest mean population share over the final ten days of a selected horizon. For day 100 it averages shares from days 91 through 100 inclusive. Each day counts equally, even when the population changes. Ties use the first strategy in simulation order. There is no winner if the population dies out.

The displayed win probability and the eventual population share are different quantities. A strategy could win most repeats of an experiment while accounting for less than half of all birds.

## Reproduction

The bundled [browser model](../src/long-model.js) is ready to use. To repeat training and evaluation, install the [development dependencies](README.md) and run from the project root.

```sh
.venv/bin/python ml/test_long.py
.venv/bin/python ml/dominance.py all
npm test
npm run dominance
npm run build
```

The full experiment runs tens of thousands of worlds. Expect sustained CPU use for several minutes. Set `FLOCK_WORKERS=2` to limit the number of simulation workers. The default is at most eight. Generated worlds and intermediate arrays remain under the ignored `ml/.cache/` directory. Only the model and [aggregate results](long-metrics.json) are distributed.

The fixed recipe reproduces the selected architecture and endpoint of the original experiment. It generates new synthetic data in the browser engine. A fresh hyperparameter search is outside this reproduction. Numerical differences across runtimes and library versions can change individual trajectories or fitted trees.

## Protocol

| Partition | Worlds | Purpose |
| --- | ---: | --- |
| Natural training | 20,000 | Balanced numbers of enabled strategies from one to five |
| Targeted training | 6,000 | 2,000 with four or five well-represented strategies, 1,500 equal-share UI setups, 1,000 small populations, 1,000 parameter boundaries, 500 Dove-rich setups |
| Calibration | 1,900 | 1,000 natural worlds and 300 each from the UI, small and Dove panels |
| Test | 2,900 | A separate 2,000 natural worlds and the same three panel sizes |

[Scenario generation](scenarios.py) assigns disjoint seed blocks to worlds and their continuations. Natural scenarios use Dirichlet(1), equal and Dirichlet(0.3) starting proportions with probabilities 70%, 20% and 10%. Population is usually 50–1,000, with extra cases at 1, 2, 5, 20, 1,200 and 2,000. Food ranges from 50 to 300. Experiments with fewer patches remain playable and carry a warning.

The [batch engine](../src/model.js) retains the two earliest arrivals per food patch. It shares encounter resolution, costs, fertility, mutation and the random stream with interactive playback. Tests check identical censuses and final bird state.

For 4,000 randomly chosen competitive starts, [the generator](rollout.cjs) branches five times from day zero and five times after day five. Each branch retains the observed birds but draws fresh food and future randomness. All branches stay in the training partition. Each selected start contributes a histogram of six outcomes to training, including the original. Other starts contribute one outcome. This produces 46,000 weighted votes. Day-five branches measure repeat agreement separately. Their weight in the original selected long-run forecast was zero. The long-run forecast stays fixed during playback.

## Features available before day one

[One feature function](../src/dominance.js) serves both training and the browser. The 64 inputs follow this order.

| Count | Inputs |
| ---: | --- |
| 11 | Value, fight cost, mutation probability, population, food, reproduction threshold, horizon, two trait noise scales and two upkeep factors |
| 11 | Five enabled flags, number of enabled strategies and five realized starting shares |
| 7 | Value/cost, food per bird, food budget relative to upkeep, reproduction margin, relative cost, horizon times mutation and density |
| 30 | Mean and standard deviation of size and speed, scaled nearest-neighbor distance and same-strategy neighbor frequency for each type |
| 5 | Expected local payoff for each strategy |

Neighborhoods use up to 64 evenly sampled birds of each type and up to four nearest neighbors per bird. Expected payoff averages up to 16 sampled birds per type against each other. Relative speed weights the two arrival orders and relative size weights the two fight outcomes. The estimates use the known rules and initial traits. Neither the seed nor any future resource location or outcome enters the model.

## Estimation and validation

The [NumPy trainer](ensemble.py) standardizes features with training statistics and fits both models with outcome counts.

- One hidden layer with 128 ReLU units, softmax, Adam, learning rate 0.001, L2 penalty 0.001, batch size 256, 60 epochs.
- Multiclass histogram gradient boosting with 150 rounds of five depth-five trees, 128 bins, learning rate 0.1, minimum leaf size 20 and L2 penalty 1.

The predictor averages probabilities equally, masks disabled strategies and renormalizes. The confidence cutoff is the lowest threshold from 0.50 to 0.95 in increments of 0.05 achieving at least 90% accuracy on at least 50 competitive natural calibration runs. The fallback is 0.80.

The shortlist always contains the highest probability strategy. For each class, the calibration threshold is the ceil(0.9 × (n + 1))-th largest true-class probability across competitive calibration worlds won by that class. At most one other eligible strategy is added, ranked by excess over its threshold. Capping the list means 90% coverage is a target, not a guarantee. A single starting type gets a single choice. Mutation can still introduce an enabled strategy that started with zero birds.

The training command freezes and hashes the serialized parameters before generating test outcomes. [Parity checks](verify-long.cjs) require agreement on every held-out probability within 1e-10 and every shortlisted class before writing the browser export. The SHA-256 in the report covers the model JSON payload, excluding the JavaScript wrapper and descriptive cohort metrics.

## How to read the scores

The headline uses natural test worlds with at least two strategies actually present on day zero. A strategy with zero initial birds does not count toward this cohort even if enabled. Confidence intervals are 95% Wilson intervals. Top-choice accuracy, accuracy conditional on high confidence, and shortlist coverage answer different questions. The initial-share baseline picks the most numerous starting strategy with stable tie breaking.

See [the full report](long-metrics.json) for group sizes, accuracy, macro-F1, Brier score, log loss, calibration error in ten equal-width bins, selective accuracy and shortlist coverage. The separate [20-day task](README.md) measures a different target and has its own training distribution.

## Results for 0.2.0

Of the 2,000 natural test worlds, 1,532 were competitive. The top choice was correct in **82.0%** of these worlds (95% interval 80.0–83.8%). The most numerous starting strategy won in 39.1%. Brier score was 0.238 and calibration error was 0.017.

| Starting strategies present | Worlds | Top choice | Shortlist coverage |
| --- | ---: | ---: | ---: |
| 2 | 423 | 89.6% | 96.2% |
| 3 | 396 | 86.4% | 91.7% |
| 4 | 378 | 76.7% | 86.0% |
| 5 | 335 | 73.1% | 82.4% |
| All competitive | 1,532 | 82.0% | 89.5% |

With a calibrated cutoff of 0.65, the model made high-confidence predictions for 1,204 worlds (78.6% coverage). Accuracy within that subset was 91.2%. The shortlist averaged 1.19 strategies.

The additional competitive panels scored 78.2% on UI settings, 72.0% on small populations and 83.7% on Dove-rich starts. These figures are separate from the headline. This evaluation is now open. Further model selection needs a new, disjoint test set.
