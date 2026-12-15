# Flock · first release candidate

1. Audit the reference rules and authorship. Keep all source materials outside this new repository.
2. Implement a deterministic JavaScript model and a small command-line experiment. Check payoffs, selection, reproduction and replay with Node's test runner.
3. Build an offline meadow viewer with original pixel art, playback, experiment controls, population history and a field guide.
4. Exercise small worlds and responsive layouts in Chrome. Document the model, differences, provenance and release gates. Keep distribution local pending rights review.

## Machine learning and public release

1. Generate synthetic runs in the browser engine, keeping entire runs together for evaluation.
2. Fit encounter, payoff, dominance and trajectory models. Compare exported JavaScript predictions with Python before shipping.
3. Add an offline lab, rerun browser and replay tests, and document the metrics and limits.
4. License the independent work under MIT. Audit the exact source archive and publish the verified build.

## Long-horizon dominance

- Rebuild v4's endpoint over 80–200 days, with configurable evolution and an average of ten daily shares. Keep the day-20 experiment separate.
- Generate 20,000 natural and 6,000 targeted training worlds. Take five independent continuations from each of days zero and five for 4,000 competitive starts. The deployed v4 day-five weight is fixed at zero.
- Use the original 64 initial features, standardized soft-count MLP (128 ReLU units, Adam, 60 epochs) and histogram gradient boosting (150 rounds, depth 5, 128 bins). Average probabilities equally and mask disabled classes.
- Calibrate class thresholds on 1,000 separate natural worlds and 900 panel worlds. Freeze the model before scoring 2,000 new natural worlds and UI, small and Dove panels. Report competitive runs, subsets, calibration, coverage and comparison with current shares.
- Verify browser inference against the training implementation, run replay and end-to-end checks, then release.
