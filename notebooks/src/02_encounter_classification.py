# %% [markdown]
# # 02. Encounter Outcome Classification (Leakage-Free)
#
# **Task:** predict the outcome of a contested two-bird food encounter:
# `0 = First wins`, `1 = Second wins`, `2 = Share`.
#
# **Strict invariants:**
# - **No action leakage:** only pre-decision observables (strategies, body sizes, speeds,
#   distances, V, C, resource count) enter the feature vector—never realized `action_a`,
#   `action_b`, or `payoff`.
# - **Grouped splits by `world_id`:** encounters from the same simulation run correlate, so
#   all train/test splits and k-fold CV partitions group strictly by world ID.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression as SkLogReg
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier as SkKNN
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from scratch import (
    KNNClassifier,
    LogisticRegressionOvR,
    StandardScaler,
    accuracy,
    confusion_matrix,
    cross_val_score,
    grouped_train_test_split,
    learning_curve,
    one_hot,
    precision_recall_f1,
    roc_auc_ovr,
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
data = json.loads((ROOT / "ml" / ".cache" / "research" / "encounters.json").read_text(encoding="utf-8"))
encounters = data["encounters"]
CLASS_NAMES = ["First wins", "Second wins", "Share"]

world_ids = np.array([e["world_id"] for e in encounters])
y = np.array([e["label"] for e in encounters], dtype=int)
kinds = np.array([e["kind"] for e in encounters])

# Pre-decision feature matrix (no actions, no payoffs, no seed).
sa_oh = one_hot([e["strategy_a"] for e in encounters], 5)
sb_oh = one_hot([e["strategy_b"] for e in encounters], 5)
size_a = np.array([e["size_a"] for e in encounters])
size_b = np.array([e["size_b"] for e in encounters])
num_feats = np.column_stack(
    [
        size_a,
        size_b,
        size_a / (size_a + size_b),
        (size_a >= size_b).astype(float),
        [e["speed_a"] for e in encounters],
        [e["speed_b"] for e in encounters],
        [e["dist_a"] for e in encounters],
        [e["dist_b"] for e in encounters],
        [e["value"] for e in encounters],
        [e["cost"] for e in encounters],
        [e["n_resources"] for e in encounters],
    ]
)
X = np.hstack([sa_oh, sb_oh, num_feats])
X_browser = np.array([e["matchup_vec"] for e in encounters], dtype=float)

tr_idx, te_idx = grouped_train_test_split(world_ids, test_size=0.25, seed=42)
assert len(set(world_ids[tr_idx]) & set(world_ids[te_idx])) == 0
print(f"Total encounters: {len(y):,} | Train: {len(tr_idx):,} | Held-out test: {len(te_idx):,}")
print(f"Unique worlds:    Train={len(set(world_ids[tr_idx]))}, Test={len(set(world_ids[te_idx]))}")
print(f"Fight share in test (irreducible coin-flip noise floor): {np.mean(kinds[te_idx] == 'fight'):.1%}")

# %% [markdown]
# ## 1. From-Scratch NumPy Models vs. `scikit-learn` Benchmarks
#
# We compare our from-scratch `LogisticRegressionOvR` and chunked `KNNClassifier` directly
# against `scikit-learn`, plus linear/RBF SVMs and the compact 4-feature `DecisionTree`
# architecture shipped inside Flock's offline browser lab (`src/trained.js`).

# %%
scaler = StandardScaler().fit(X[tr_idx])
X_tr, X_te = scaler.transform(X[tr_idx]), scaler.transform(X[te_idx])
y_tr, y_te = y[tr_idx], y[te_idx]

# Subsample training encounters (from train worlds only) for kernel SVM & k-NN speed.
rng = np.random.default_rng(42)
sub = rng.choice(len(tr_idx), size=min(len(tr_idx), 5000), replace=False)

results = []


def evaluate(name, proba):
    pred = proba.argmax(axis=1)
    acc = accuracy(y_te, pred)
    _, _, f1 = precision_recall_f1(y_te, pred, n_classes=3, average="macro")
    auc = roc_auc_ovr(y_te, proba, n_classes=3)
    results.append((name, acc, f1, auc, pred, proba))
    return pred, proba


own_lr = LogisticRegressionOvR(lr=0.25, max_iter=600, l2=1e-3).fit(X_tr, y_tr)
evaluate("NumPy LogReg OvR (scratch)", own_lr.predict_proba(X_te))

sk_lr = OneVsRestClassifier(SkLogReg(max_iter=1000)).fit(X_tr, y_tr)
evaluate("sklearn LogReg OvR", sk_lr.predict_proba(X_te))

own_knn = KNNClassifier(k=15).fit(X_tr[sub], y_tr[sub])
evaluate("NumPy k-NN k=15 (scratch)", own_knn.predict_proba(X_te))

sk_knn = SkKNN(n_neighbors=15).fit(X_tr[sub], y_tr[sub])
evaluate("sklearn k-NN k=15", sk_knn.predict_proba(X_te))

dt_browser = DecisionTreeClassifier(max_depth=12, min_samples_leaf=60, random_state=11).fit(
    X_browser[tr_idx], y_tr
)
evaluate("DecisionTree (4 browser feats)", dt_browser.predict_proba(X_browser[te_idx]))

svm_lin = CalibratedClassifierCV(SVC(kernel="linear"), ensemble=False).fit(X_tr[sub], y_tr[sub])
evaluate("sklearn SVM (linear)", svm_lin.predict_proba(X_te))

svm_rbf = CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False).fit(X_tr[sub], y_tr[sub])
evaluate("sklearn SVM (RBF)", svm_rbf.predict_proba(X_te))

# Check numeric parity of NumPy k-NN vs sklearn k-NN on held-out test set.
knn_parity = np.mean(own_knn.predict(X_te) == sk_knn.predict(X_te))
print(f"k-NN prediction agreement (NumPy scratch vs sklearn): {knn_parity:.4%}\n")

print(f"{'Model':<32} | {'Accuracy':>8} | {'Macro-F1':>8} | {'ROC-AUC':>8}")
print("-" * 66)
for name, acc, f1, auc, _, _ in results:
    print(f"{name:<32} | {acc:8.4f} | {f1:8.4f} | {auc:8.4f}")

# %% [markdown]
# ## 2. Grouped 5-Fold Cross-Validation & Diagnostics

# %%
cv_scores = cross_val_score(
    lambda: LogisticRegressionOvR(lr=0.25, max_iter=400, l2=1e-3),
    X,
    y,
    groups=world_ids,
    metric_fn=accuracy,
    k=5,
    scale=True,
    seed=42,
)
print(f"Grouped 5-fold CV (NumPy LogReg OvR): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# Compare deterministic non-fight encounters vs stochastic Hawk×Hawk fights on the best model.
best_name, _, _, _, best_pred, _ = max(results, key=lambda r: r[1])
fight_mask = kinds[te_idx] == "fight"
print(f"Best model: {best_name}")
print(f"  Accuracy on deterministic non-fight encounters: {accuracy(y_te[~fight_mask], best_pred[~fight_mask]):.2%}")
print(f"  Accuracy on stochastic Hawk×Hawk fights:        {accuracy(y_te[fight_mask], best_pred[fight_mask]):.2%}")

# %%
cm = confusion_matrix(y_te, best_pred, n_classes=3)
cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

sizes, tr_curve, va_curve = learning_curve(
    lambda: LogisticRegressionOvR(lr=0.25, max_iter=350, l2=1e-3),
    X[tr_idx],
    y_tr,
    X[te_idx],
    y_te,
    metric_fn=accuracy,
    fractions=(0.05, 0.15, 0.3, 0.5, 0.75, 1.0),
    scale=True,
    seed=42,
)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

im = axes[0].imshow(cm_norm, vmin=0, vmax=1, cmap="Blues")
axes[0].set_xticks(range(3), CLASS_NAMES, rotation=15)
axes[0].set_yticks(range(3), CLASS_NAMES)
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("True")
axes[0].set_title(f"Confusion Matrix ({best_name})")
axes[0].grid(False)
for i in range(3):
    for j in range(3):
        axes[0].text(
            j,
            i,
            f"{cm[i, j]}\n({cm_norm[i, j]:.1%})",
            ha="center",
            va="center",
            color="white" if cm_norm[i, j] > 0.55 else "#1b242c",
            fontsize=9,
        )
fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

axes[1].plot(sizes, tr_curve * 100, "o-", label="Train accuracy", color="#52aafc", linewidth=2)
axes[1].plot(sizes, va_curve * 100, "s-", label="Held-out world accuracy", color="#ff6244", linewidth=2)
axes[1].set_title("Learning Curve (NumPy LogReg OvR)")
axes[1].set_xlabel("Training encounters")
axes[1].set_ylabel("Accuracy (%)")
axes[1].legend(frameon=False)

fig.tight_layout()
plt.show()

# %% [markdown]
# ### Key Takeaways
# - From-scratch NumPy `LogisticRegressionOvR` and `KNNClassifier` match `scikit-learn`
#   to within numerical tolerance (and k-NN achieves near-100% prediction agreement).
# - Non-linear models (DecisionTree, RBF SVM) beat linear OvR because Assessor and
#   Retaliator rules depend on `(strategy_a, strategy_b, size_a >= size_b)` interactions.
# - Nearly all remaining errors come from **escalated fights**, where the true outcome is
#   a Bernoulli draw with `p = size_a / (size_a + size_b)`.
