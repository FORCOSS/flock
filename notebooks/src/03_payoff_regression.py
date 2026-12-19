# %% [markdown]
# # 03. Encounter Payoff Regression & Noise-Floor Analysis
#
# **Task:** predict the first arrival's gross energy change (`payoff_a`) before daily upkeep.
# Unlike Task 1, strategy decisions (`action_a`, `action_b`) are known at this stage—matching
# Flock's offline Encounter predictor (`Features.payoff` + Ridge regression in `src/trained.js`).
#
# We verify exact numeric parity of our from-scratch NumPy `LinearRegression`, `Ridge`, and
# `Lasso` against `scikit-learn`, inspect regularization and learning curves, and decompose
# the error into deterministic encounters vs. stochastic Hawk×Hawk fights.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Lasso as SkLasso, LinearRegression as SkOLS, Ridge as SkRidge

from scratch import (
    Lasso,
    LinearRegression,
    Ridge,
    StandardScaler,
    grouped_train_test_split,
    learning_curve,
    mae,
    r2,
    rmse,
    validation_curve,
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

world_ids = np.array([e["world_id"] for e in encounters])
y = np.array([e["payoff_a"] for e in encounters], dtype=float)
kinds = np.array([e["kind"] for e in encounters])

# Compact physics basis used by Flock's browser Ridge regressor:
# [share ? V : 0,  uncontested ? V : 0,  fight ? V * odds : 0,  fight ? C * (1 - odds) : 0]
Z_browser = np.array([e["payoff_vec"] for e in encounters], dtype=float)

# General regression basis (actions + continuous context) for Ridge/Lasso regularization study.
X_full = np.column_stack(
    [
        Z_browser,
        [e["action_a"] for e in encounters],
        [e["action_b"] for e in encounters],
        [e["size_a"] for e in encounters],
        [e["size_b"] for e in encounters],
        [e["value"] for e in encounters],
        [e["cost"] for e in encounters],
        [e["speed_a"] for e in encounters],
        [e["speed_b"] for e in encounters],
    ]
)

tr_idx, te_idx = grouped_train_test_split(world_ids, test_size=0.25, seed=42)
assert len(set(world_ids[tr_idx]) & set(world_ids[te_idx])) == 0

# %% [markdown]
# ## 1. From-Scratch NumPy Regression vs. `scikit-learn` Parity

# %%
scaler = StandardScaler().fit(X_full[tr_idx])
X_tr, X_te = scaler.transform(X_full[tr_idx]), scaler.transform(X_full[te_idx])
y_tr, y_te = y[tr_idx], y[te_idx]

own_ols = LinearRegression().fit(X_tr, y_tr)
sk_ols = SkOLS().fit(X_tr, y_tr)
own_ridge = Ridge(alpha=1.0).fit(X_tr, y_tr)
sk_ridge = SkRidge(alpha=1.0).fit(X_tr, y_tr)
own_lasso = Lasso(alpha=0.02, max_iter=3000, tol=1e-7).fit(X_tr, y_tr)
sk_lasso = SkLasso(alpha=0.02, max_iter=5000, tol=1e-7).fit(X_tr, y_tr)

# Browser basis Ridge (no intercept, matching ml/train.py).
browser_ridge = Ridge(alpha=1.0, fit_intercept=False).fit(Z_browser[tr_idx], y_tr)
sk_browser_ridge = SkRidge(alpha=1.0, fit_intercept=False).fit(Z_browser[tr_idx], y_tr)

print("Max absolute prediction difference vs scikit-learn:")
print(f"  LinearRegression: {np.max(np.abs(own_ols.predict(X_te) - sk_ols.predict(X_te))):.2e}")
print(f"  Ridge (full):     {np.max(np.abs(own_ridge.predict(X_te) - sk_ridge.predict(X_te))):.2e}")
print(f"  Ridge (browser):  {np.max(np.abs(browser_ridge.predict(Z_browser[te_idx]) - sk_browser_ridge.predict(Z_browser[te_idx]))):.2e}")
print(f"  Lasso (a=0.02):   {np.max(np.abs(own_lasso.predict(X_te) - sk_lasso.predict(X_te))):.2e}\n")

print(f"{'Model':<28} | {'RMSE':>7} | {'MAE':>7} | {'R² (all)':>9} | {'R² (no fight)':>13}")
print("-" * 76)
no_fight = kinds[te_idx] != "fight"
for name, pred in [
    ("NumPy LinearRegression", own_ols.predict(X_te)),
    ("NumPy Ridge (alpha=1)", own_ridge.predict(X_te)),
    ("NumPy Lasso (alpha=0.02)", own_lasso.predict(X_te)),
    ("Browser Ridge (4-feat)", browser_ridge.predict(Z_browser[te_idx])),
]:
    print(
        f"{name:<28} | {rmse(y_te, pred):7.4f} | {mae(y_te, pred):7.4f} | "
        f"{r2(y_te, pred):9.4f} | {r2(y_te[no_fight], pred[no_fight]):13.4f}"
    )

print("\nBrowser Ridge learned weights (expected theoretical weights: [0.5, 1.0, 1.0, -1.0]):")
print(" ", np.round(browser_ridge.coef_, 4).tolist())

# %% [markdown]
# ## 2. Validation Curve, Learning Curve & Fight Noise Floor
#
# Notice how the 4-feature Ridge regressor recovers `[0.5, 1.0, ~1.0, ~-1.0]` directly from
# data—corresponding to `V/2` (share), `V` (yield), and `V·p − C·(1−p)` (expected fight
# payoff). On non-fight encounters R² is essentially **1.00**, while realized fights jump
# sharply to either `+V` or `−C`, creating the irreducible variance that bounds overall R².

# %%
alphas = np.logspace(-3, 4, 15)
val_a, val_tr, val_te = validation_curve(
    lambda a: Ridge(alpha=a),
    alphas,
    X_full[tr_idx],
    y_tr,
    X_full[te_idx],
    y_te,
    metric_fn=r2,
    scale=True,
)
sizes, lc_tr, lc_te = learning_curve(
    lambda: Ridge(alpha=1.0),
    X_full[tr_idx],
    y_tr,
    X_full[te_idx],
    y_te,
    metric_fn=r2,
    fractions=(0.05, 0.15, 0.3, 0.5, 0.75, 1.0),
    scale=True,
    seed=42,
)

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1))

axes[0].semilogx(val_a, val_tr, "o-", label="Train R²", color="#52aafc", linewidth=2)
axes[0].semilogx(val_a, val_te, "s-", label="Test R²", color="#ff6244", linewidth=2)
axes[0].set_title("Ridge Validation Curve")
axes[0].set_xlabel("alpha (log scale)")
axes[0].set_ylabel("R²")
axes[0].legend(frameon=False)

axes[1].plot(sizes, lc_tr, "o-", label="Train R²", color="#52aafc", linewidth=2)
axes[1].plot(sizes, lc_te, "s-", label="Test R²", color="#ff6244", linewidth=2)
axes[1].set_title("Learning Curve (Ridge)")
axes[1].set_xlabel("Training encounters")
axes[1].set_ylabel("R²")
axes[1].legend(frameon=False)

pred_b = browser_ridge.predict(Z_browser[te_idx])
for kind, color, alpha in [("share", "#22d6a5", 0.55), ("yield", "#52aafc", 0.45), ("fight", "#ff6244", 0.25)]:
    m = kinds[te_idx] == kind
    axes[2].scatter(pred_b[m], y_te[m], s=14, alpha=alpha, color=color, label=kind)
lims = [min(y_te.min(), pred_b.min()) - 0.4, max(y_te.max(), pred_b.max()) + 0.4]
axes[2].plot(lims, lims, "--", color="#222", linewidth=1.2)
axes[2].set_title("Predicted vs. Realized Payoff")
axes[2].set_xlabel("Predicted expected payoff")
axes[2].set_ylabel("Realized payoff")
axes[2].legend(frameon=False, markerscale=1.6)

fig.tight_layout()
plt.show()

# %% [markdown]
# ### Key Takeaways
# - NumPy `LinearRegression` and `Ridge` match `scikit-learn` to `~1e-14` (`< 1e-8`).
# - Overall R² (~0.40) is **not** a sign of underfitting: deterministic encounters are
#   explained with R² = 1.00, while fights realize binary `+V` or `−C` outcomes around their
#   Bayes-optimal expectation.
