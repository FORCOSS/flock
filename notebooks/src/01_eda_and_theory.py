# %% [markdown]
# # 01. Exploratory Data Analysis & Classical ESS Theory
#
# This notebook analyzes synthetic worlds generated directly by Flock's JavaScript
# simulation engine ([`src/model.js`](../src/model.js)). We inspect:
#
# 1. Encounter outcome distributions and 5×5 strategy matchup dynamics.
# 2. Population shares and quantitative trait evolution (`size`, `speed`, `energy`).
# 3. **Ecological Flock vs. classical Hawk–Dove ESS (`V / C`)**: why discrete survival
#    and reproduction thresholds cause ecological Hawk–Dove populations to diverge from
#    textbook replicator dynamics.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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
enc_data = json.loads((CACHE / "encounters.json").read_text(encoding="utf-8"))
ess_data = json.loads((CACHE / "ess_sweep.json").read_text(encoding="utf-8"))

TYPES = enc_data["types"]
COLORS = ["#52aafc", "#ff6244", "#ffbf25", "#af79fc", "#22d6a5"]
encounters = enc_data["encounters"]
daily = enc_data["daily"]

labels = np.array([e["label"] for e in encounters])
kinds = np.array([e["kind"] for e in encounters])
print(f"Worlds simulated:   {len(enc_data['worlds'])}")
print(f"Sampled encounters: {len(encounters):,}")
print(
    "Outcome classes:    "
    f"First wins={np.mean(labels == 0):.1%}, "
    f"Second wins={np.mean(labels == 1):.1%}, "
    f"Share={np.mean(labels == 2):.1%}"
)
print(
    "Encounter kinds:    "
    f"share={np.mean(kinds == 'share'):.1%}, "
    f"yield={np.mean(kinds == 'yield'):.1%}, "
    f"fight={np.mean(kinds == 'fight'):.1%}"
)

# %% [markdown]
# ## 1. Population & Trait Dynamics Across 5-Strategy Worlds
#
# Averaging across 5-strategy worlds highlights how fast selection shifts strategy shares
# and nudges mean body size and travel speed away from the founding N(1.0, 0.15) draw.

# %%
days = sorted({row["day"] for row in daily})
mean_shares = np.zeros((len(days), len(TYPES)))
mean_size = np.zeros(len(days))
mean_speed = np.zeros(len(days))
mean_energy = np.zeros(len(days))

for idx, d in enumerate(days):
    rows = [r for r in daily if r["day"] == d]
    mean_shares[idx] = np.mean([r["shares"] for r in rows], axis=0)
    mean_size[idx] = np.mean([r["mean_size"] for r in rows])
    mean_speed[idx] = np.mean([r["mean_speed"] for r in rows])
    mean_energy[idx] = np.mean([r["mean_energy"] for r in rows])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for i, (name, color) in enumerate(zip(TYPES, COLORS)):
    axes[0].plot(days, mean_shares[:, i] * 100, label=name, color=color, linewidth=2.2)
axes[0].set_title("Mean Strategy Shares (5-Strategy Worlds)")
axes[0].set_xlabel("Day")
axes[0].set_ylabel("Share (%)")
axes[0].legend(frameon=False, ncol=2)

axes[1].plot(days, mean_size, label="Mean Size", color="#ffbf25", linewidth=2.2)
axes[1].plot(days, mean_speed, label="Mean Speed", color="#52aafc", linewidth=2.2)
axes[1].axhline(1.0, color="#666", linestyle="--", linewidth=1, label="Founding mean (1.0)")
axes[1].set_title("Quantitative Trait Evolution")
axes[1].set_xlabel("Day")
axes[1].set_ylabel("Trait value")
axes[1].legend(frameon=False)

fig.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Ordered 5×5 Strategy Matchup Matrix
#
# In every contested patch, **Bird A** arrives first (the resource owner for Bourgeois) and
# **Bird B** arrives second. The heatmaps below show Bird A's empirical win rate and the
# probability of an escalated Hawk×Hawk fight for every ordered pair.

# %%
win_a = np.full((5, 5), np.nan)
fight_rate = np.full((5, 5), np.nan)
sa = np.array([e["strategy_a"] for e in encounters])
sb = np.array([e["strategy_b"] for e in encounters])

for i in range(5):
    for j in range(5):
        mask = (sa == i) & (sb == j)
        if mask.any():
            win_a[i, j] = np.mean(labels[mask] == 0)
            fight_rate[i, j] = np.mean(kinds[mask] == "fight")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
for ax, mat, title, cmap in [
    (axes[0], win_a, "First-Arrival (A) Win Rate", "YlGnBu"),
    (axes[1], fight_rate, "Escalated Fight Probability", "OrRd"),
]:
    im = ax.imshow(mat, vmin=0, vmax=1, cmap=cmap)
    ax.set_xticks(range(5), TYPES, rotation=25, ha="right")
    ax.set_yticks(range(5), TYPES)
    ax.set_xlabel("Second arrival (B)")
    ax.set_ylabel("First arrival (A)")
    ax.set_title(title)
    ax.grid(False)
    for i in range(5):
        for j in range(5):
            if np.isfinite(mat[i, j]):
                val = mat[i, j]
                ax.text(
                    j,
                    i,
                    f"{val:.0%}",
                    ha="center",
                    va="center",
                    color="white" if val > 0.58 else "#1b242c",
                    fontsize=9,
                    fontweight="bold",
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

fig.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Ecological Simulation vs. Classical Hawk–Dove ESS
#
# In classical two-strategy replicator dynamics with random pairwise mixing, the mixed
# evolutionarily stable strategy (ESS) equilibrium is `p*(Hawk) = min(1, V / C)`.
#
# Flock is an **ecological** spatial simulation: energy accumulates across days, losers
# die at `energy <= 0`, and winners reproduce immediately once `energy >= 2`. Because death
# truncates losses at zero, increasing fight cost `C` beyond the lethal threshold stops
# further penalizing the loser's reproductive output—shifting equilibria strongly toward
# Hawks compared to the linear `V / C` line.

# %%
rows = ess_data["rows"]
fig, ax = plt.subplots(figsize=(7.8, 4.5))

v_grid = np.linspace(0.2, 1.55, 100)
ax.plot(v_grid, np.minimum(1.0, v_grid) * 100, "--", color="#222", linewidth=1.8, label="Classical ESS: min(1, V/C)")

for mut, color, marker in [(0.0, "#ff6244", "o"), (0.02, "#52aafc", "s")]:
    subset = [r for r in rows if r["mutation"] == mut and r["observed_mean"] is not None]
    xs = [r["v_over_c"] for r in subset]
    ys = [r["observed_mean"] * 100 for r in subset]
    es = [r["observed_std"] * 100 for r in subset]
    ax.errorbar(
        xs,
        ys,
        yerr=es,
        fmt=f"-{marker}",
        color=color,
        linewidth=2,
        capsize=3,
        label=f"Flock observed (mutation={mut:.0%})",
    )

ax.set_title("2-Strategy Dove vs. Hawk: Ecological Flock vs. Classical ESS")
ax.set_xlabel("Resource-to-cost ratio (V / C)")
ax.set_ylabel("Final 10-day mean Hawk share (%)")
ax.set_ylim(-5, 108)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
plt.show()

print(f"{'Mut':>5} | {'V/C':>5} | {'Classical ESS':>13} | {'Observed Hawk':>14} | {'Survived':>8}")
print("-" * 58)
for r in rows:
    obs = f"{r['observed_mean']:.1%} ± {r['observed_std']:.1%}" if r["observed_mean"] is not None else "extinct"
    print(f"{r['mutation']:5.2f} | {r['v_over_c']:5.2f} | {r['classical_ess']:13.1%} | {obs:>14} | {r['n_survived']:>5}/15")

# %% [markdown]
# ### Key Takeaways
# - **Arrival order and size decide most matchups deterministically** (Bourgeois wins as
#   first arrival against peaceful opponents; Assessor attacks smaller/equal opponents).
# - **Hawk×Hawk fights are stochastic coin flips weighted by `sizeA / (sizeA + sizeB)`**,
#   creating an irreducible noise floor for encounter-level prediction tasks.
# - **Ecological survival truncation breaks classical linear ESS scaling**: Hawks dominate
#   even when `V / C < 1`, confirming that Flock models an ecological population process
#   rather than continuous replicator equations.
