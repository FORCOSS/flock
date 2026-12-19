# %% [markdown]
# # 04. Long-Horizon Dominance Ensemble & 20-Day Trajectory Clustering
#
# This notebook covers the two world-level ML problems in Flock:
#
# - **Part A — Long-Horizon Dominance (80–200 days):** live evaluation of Flock's shipped
#   64-feature NumPy `MLP + HistGBM` ensemble ([`src/long-model.js`](../src/long-model.js)),
#   live Python↔JS parity verification (`ml/ensemble.py` vs. browser JS), probability
#   calibration (reliability diagram & ECE), selective confidence curve, conformal shortlist
#   coverage, and feature-group ablation.
# - **Part B — 20-Day Trajectory Clustering:** unsupervised structure of population
#   trajectories using from-scratch NumPy `PCA` and `KMeans++` plus `sklearn` `DBSCAN`.

# %%
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN

from ensemble import predict as predict_ensemble
from scratch import (
    KMeans,
    LogisticRegressionOvR,
    PCA,
    StandardScaler,
    accuracy,
    brier_score,
    expected_calibration_error,
    grouped_train_test_split,
    precision_recall_f1,
    silhouette_score,
)

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

ROOT = Path.cwd()
CACHE = ROOT / "ml" / ".cache" / "research"
dom_data = json.loads((CACHE / "dominance_eval.json").read_text(encoding="utf-8"))
traj_data = json.loads((CACHE / "trajectories.json").read_text(encoding="utf-8"))
frozen_report = json.loads((ROOT / "ml" / "long-metrics.json").read_text(encoding="utf-8"))

# Extract the exact serialized LongModel JSON from src/long-model.js.
raw_js = (ROOT / "src" / "long-model.js").read_text(encoding="utf-8")
match = re.search(r"const LongModel = (\{.*\});", raw_js)
assert match, "Could not parse LongModel from src/long-model.js"
long_model = json.loads(match.group(1))

TYPES = dom_data["types"]
dom_rows = dom_data["rows"]
X_dom = np.array([r["features"] for r in dom_rows], dtype=float)
y_dom = np.array([r["winner"] for r in dom_rows], dtype=int)
present_dom = np.array([r["present"] for r in dom_rows], dtype=int)
js_scores = np.array([r["js_scores"] for r in dom_rows], dtype=float)
js_choices = [r["js_choices"] for r in dom_rows]

# Live Python <-> JS parity verification on fresh held-out worlds.
py_scores = predict_ensemble(long_model, X_dom)
max_parity_diff = float(np.max(np.abs(py_scores - js_scores)))
assert max_parity_diff < 1e-10, f"Python/JS parity drift: {max_parity_diff}"

pred_dom = py_scores.argmax(axis=1)
init_baseline = X_dom[:, 17:22].argmax(axis=1)
in_shortlist = np.array([y_dom[i] in js_choices[i] for i in range(len(y_dom))])
mean_set_size = float(np.mean([len(c) for c in js_choices]))

print(f"Fresh held-out competitive worlds: {len(y_dom)}")
print(f"Live Python <-> JS max probability diff: {max_parity_diff:.2e} (threshold < 1e-10)")
print("\nFresh batch vs. frozen 1,532-world benchmark (ml/long-metrics.json):")
nat = frozen_report["natural"]
print(f"  Top-1 accuracy:       {accuracy(y_dom, pred_dom):.1%}   (frozen natural: {nat['accuracy']:.1%})")
print(f"  Initial-share base:   {accuracy(y_dom, init_baseline):.1%}   (frozen natural: {nat['initial_share_baseline']:.1%})")
print(f"  Macro-F1:             {precision_recall_f1(y_dom, pred_dom, 5)[2]:.3f}   (frozen natural: {nat['macro_f1']:.3f})")
print(f"  Brier score:          {brier_score(y_dom, py_scores):.3f}   (frozen natural: {nat['brier']:.3f})")
print(f"  Calibration (ECE):    {expected_calibration_error(y_dom, py_scores):.3f}   (frozen natural: {nat['calibration_error']:.3f})")
print(f"  Shortlist coverage:   {in_shortlist.mean():.1%}   (frozen natural: {nat['set_coverage']:.1%}, avg size {mean_set_size:.2f})")

# %% [markdown]
# ## Part A. Calibration, Cohort Breakdown & Feature-Group Ablation
#
# The 64 starting features combine four groups (all computed on day 0 without touching the RNG):
# 1. **Parameters + mask + initial shares** (22 features)
# 2. **Derived ecological ratios** (`V/C`, food per bird, food budget, etc. — 7 features)
# 3. **Initial trait & neighborhood geometry** (mean/std size & speed, NN distance, same-type neighbors — 30 features)
# 4. **Analytical expected local payoff** per strategy (5 features)

# %%
# 1) Reliability diagram + 2) Selective confidence + 3) Cohort breakdown (2..5 strategies)
conf = py_scores.max(axis=1)
correct = (pred_dom == y_dom).astype(float)
bin_edges = np.linspace(0.0, 1.0, 11)
bin_conf, bin_acc, bin_n = [], [], []
for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
    mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
    if mask.sum() >= 5:
        bin_conf.append(conf[mask].mean())
        bin_acc.append(correct[mask].mean())
        bin_n.append(int(mask.sum()))

thresholds = np.linspace(0.35, 0.90, 12)
sel_cov = [float(np.mean(conf >= t)) for t in thresholds]
sel_acc = [float(correct[conf >= t].mean()) if (conf >= t).any() else np.nan for t in thresholds]

cohorts = [2, 3, 4, 5]
cohort_acc = [accuracy(y_dom[present_dom == k], pred_dom[present_dom == k]) * 100 for k in cohorts]
cohort_set = [in_shortlist[present_dom == k].mean() * 100 for k in cohorts]
cohort_base = [accuracy(y_dom[present_dom == k], init_baseline[present_dom == k]) * 100 for k in cohorts]

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

axes[0].plot([0, 1], [0, 1], "--", color="#555", linewidth=1.2, label="Perfect calibration")
axes[0].plot(bin_conf, bin_acc, "o-", color="#52aafc", linewidth=2.2, label="Shipped MLP + HistGBM")
axes[0].set_title(f"Reliability Diagram (ECE = {expected_calibration_error(y_dom, py_scores):.3f})")
axes[0].set_xlabel("Mean predicted confidence")
axes[0].set_ylabel("Empirical accuracy")
axes[0].set_xlim(0.25, 1.02)
axes[0].set_ylim(0.25, 1.02)
axes[0].legend(frameon=False)

axes[1].plot(np.array(sel_cov) * 100, np.array(sel_acc) * 100, "o-", color="#22d6a5", linewidth=2.2)
cut = long_model["confidence"]
cut_mask = conf >= cut
axes[1].scatter(
    [cut_mask.mean() * 100],
    [correct[cut_mask].mean() * 100],
    color="#ff6244",
    s=70,
    zorder=5,
    label=f"Calibrated cutoff ({cut:.2f})",
)
axes[1].set_title("Selective Accuracy vs. Coverage")
axes[1].set_xlabel("Coverage (% of competitive worlds)")
axes[1].set_ylabel("Accuracy on confident subset (%)")
axes[1].legend(frameon=False, loc="lower left")

x_pos = np.arange(len(cohorts))
w = 0.26
axes[2].bar(x_pos - w, cohort_base, width=w, color="#9aa6b2", label="Initial-share baseline")
axes[2].bar(x_pos, cohort_acc, width=w, color="#52aafc", label="Top-1 forecast")
axes[2].bar(x_pos + w, cohort_set, width=w, color="#ffbf25", label="1–2 strategy shortlist")
axes[2].set_xticks(x_pos, [f"{k} types" for k in cohorts])
axes[2].set_ylim(0, 105)
axes[2].set_ylabel("Rate (%)")
axes[2].set_title("Performance by Active Strategy Count")
axes[2].legend(frameon=False, fontsize=8.5)

fig.tight_layout()
plt.show()

# %%
# Feature-group ablation using from-scratch NumPy LogReg OvR on the fresh evaluation worlds.
ablation_groups = [
    ("1. Params + mask + shares (22)", slice(0, 22)),
    ("2. + Derived ratios (29)", slice(0, 29)),
    ("3. + Spatial & trait stats (59)", slice(0, 59)),
    ("4. + Expected local payoff (64)", slice(0, 64)),
]
tr_a, te_a = grouped_train_test_split(np.arange(len(y_dom)), test_size=0.3, seed=7)
mask_te = X_dom[te_a, 11:16]

print(f"{'Feature Group':<36} | {'Scratch LogReg Acc':>18}")
print("-" * 58)
for label, cols in ablation_groups:
    sc = StandardScaler().fit(X_dom[tr_a, cols])
    clf = LogisticRegressionOvR(lr=0.25, max_iter=600, l2=1e-2).fit(sc.transform(X_dom[tr_a, cols]), y_dom[tr_a])
    proba = clf.predict_proba(sc.transform(X_dom[te_a, cols])) * mask_te
    acc = accuracy(y_dom[te_a], proba.argmax(axis=1))
    print(f"{label:<36} | {acc:17.1%}")
print(f"{'Shipped 64-feat MLP + HistGBM':<36} | {accuracy(y_dom[te_a], pred_dom[te_a]):17.1%}")

# %% [markdown]
# ## Part B. Unsupervised 20-Day Trajectory Clustering
#
# Each 20-day trajectory is summarized at days `0, 5, 10, 15, 20` by three quantities:
# largest strategy share, Herfindahl concentration (`sum(share^2)`), and log population
# growth (`log((1 + N_t) / (1 + N_0))`), giving a 15-dimensional trajectory vector.
# We project trajectories with our from-scratch `PCA`, sweep `KMeans++` over `k = 2..8`,
# and compare against `sklearn` `DBSCAN` and the browser's 4-cluster assignment.

# %%
traj_rows = traj_data["rows"]
X_path = np.array([r["path"] for r in traj_rows], dtype=float)
js_clusters = np.array([r["js_cluster"] for r in traj_rows], dtype=int)
Z_path = StandardScaler().fit_transform(X_path)

pca = PCA(n_components=2).fit(Z_path)
Z_2d = pca.transform(Z_path)
print(
    f"Trajectories analyzed: {len(Z_path)} | "
    f"2D PCA explained variance: {pca.explained_variance_ratio_.sum():.1%} "
    f"(PC1={pca.explained_variance_ratio_[0]:.1%}, PC2={pca.explained_variance_ratio_[1]:.1%})"
)

ks = list(range(2, 9))
inertias, silhouettes = [], []
km4 = None
for k in ks:
    km = KMeans(n_clusters=k, n_init=15, seed=12).fit(Z_path)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(Z_path, km.labels_))
    if k == 4:
        km4 = km

db_labels = DBSCAN(eps=0.9, min_samples=10).fit_predict(Z_path)
n_db_clusters = len(set(db_labels) - {-1})
noise_frac = float(np.mean(db_labels == -1))

print(f"From-scratch KMeans++ (k=4): silhouette={silhouettes[ks.index(4)]:.3f}, inertia={km4.inertia_:.1f}")
print(f"Browser Trained.path  (k=4): silhouette={silhouette_score(Z_path, js_clusters):.3f}")
print(f"sklearn DBSCAN (eps=0.9):    clusters={n_db_clusters}, noise={noise_frac:.1%}")

# %%
cluster_colors = ["#52aafc", "#ff6244", "#ffbf25", "#22d6a5"]
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

for c in range(4):
    m = km4.labels_ == c
    axes[0].scatter(Z_2d[m, 0], Z_2d[m, 1], s=14, alpha=0.65, color=cluster_colors[c], label=f"Cluster {c} (n={m.sum()})")
axes[0].set_title("20-Day Trajectories in Scratch PCA (2D)")
axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
axes[0].legend(frameon=False, fontsize=8.5, markerscale=1.4)

ax_sil = axes[1].twinx()
axes[1].plot(ks, inertias, "o-", color="#52aafc", linewidth=2, label="Inertia")
ax_sil.plot(ks, silhouettes, "s--", color="#ff6244", linewidth=2, label="Silhouette")
axes[1].set_title("K-Means++ Elbow & Silhouette")
axes[1].set_xlabel("Number of clusters (k)")
axes[1].set_ylabel("Inertia", color="#52aafc")
ax_sil.set_ylabel("Silhouette", color="#ff6244")
ax_sil.spines["top"].set_visible(False)

checkpoints = [0, 5, 10, 15, 20]
for c in range(4):
    m = km4.labels_ == c
    mean_top_share = X_path[m, 0::3].mean(axis=0) * 100
    axes[2].plot(checkpoints, mean_top_share, "o-", color=cluster_colors[c], linewidth=2.2, label=f"Cluster {c}")
axes[2].set_title("Cluster Profiles: Leading Strategy Share")
axes[2].set_xlabel("Day")
axes[2].set_ylabel("Largest share (%)")
axes[2].set_ylim(20, 105)
axes[2].legend(frameon=False, fontsize=8.5)

fig.tight_layout()
plt.show()

# %% [markdown]
# ### Key Takeaways
# - Flock's shipped browser ensemble (`src/long-model.js`) reproduces Python `ml/ensemble.py`
#   probabilities to `< 1e-10` on fresh held-out worlds and matches the frozen benchmark
#   (~82% top-1 accuracy, ~89–90% 1–2 strategy shortlist coverage, ECE < 0.02).
# - Linear OvR logistic regression plateaus around ~75% even with all 64 features, whereas
#   the nonlinear `MLP + HistGBM` blend exploits parameter/trait/payoff interactions to
#   reach ~82% top-1 accuracy.
# - Trajectory clustering separates fast-takeover, gradual-consolidation, and balanced
#   coexistence regimes cleanly in 2D PCA space.
