"""Generate independent parameter streams for the dominance experiment."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent / ".cache"
TYPES = ["Dove", "Hawk", "Bourgeois", "Retaliator", "Assessor"]
PROTOCOL = {
    "train": [
        ("natural", 20000),
        ("hard", 2000),
        ("ui", 1500),
        ("small", 1000),
        ("boundary", 1000),
        ("dove", 500),
    ],
    "validation": [("natural", 1000), ("ui", 300), ("small", 300), ("dove", 300)],
    "test": [("natural", 2000), ("ui", 300), ("small", 300), ("dove", 300)],
}
EDGES = {
    "value": (1, 4),
    "cost": (1.5, 6),
    "mutation": (0, 0.1),
    "resources": (50, 300),
    "threshold": (2, 3),
    "days": (80, 200),
    "sizeNoise": (0.05, 0.2),
    "speedNoise": (0.05, 0.2),
    "sizeCost": (0.05, 0.3),
    "speedCost": (0.05, 0.3),
}


def sample(rng, profile, n):
    sets = {k: list(combinations(TYPES, k)) for k in range(1, 6)}
    for group in sets.values():
        rng.shuffle(group)
    doves = [
        s for k in range(2, 6) for s in sets[k] if "Dove" in s and set(s) != {"Dove", "Retaliator"}
    ]
    for i in range(n):
        k, turn = (4 + i % 2, i // 2) if profile == "hard" else (1 + i % 5, i // 5)
        enabled = sets[k][turn % len(sets[k])]
        cfg = {
            key: int(rng.integers(low, high + 1))
            if key in ("resources", "days")
            else round(
                rng.uniform(low, high),
                4 if key == "mutation" else 3 if key.endswith(("Cost", "Noise")) else 2,
            )
            for key, (low, high) in EDGES.items()
        }
        pop = int(rng.integers(50, 1001))
        alpha = 1.0
        if profile == "natural":
            if i % 30 < 6:
                pop = int(rng.choice([1, 2, 5, 20, 1200, 2000]))
            alpha = rng.choice([1.0, 0.0, 0.3], p=[0.7, 0.2, 0.1])
        elif profile == "ui":
            alpha = 0.0
            cfg.update(
                value=int(rng.integers(10, 41)) / 10,
                cost=int(rng.integers(15, 61)) / 10,
                mutation=int(rng.integers(21)) * 0.005,
                resources=int(rng.integers(5, 31)) * 10,
                threshold=2.0,
                sizeNoise=0.1,
                speedNoise=0.1,
                sizeCost=0.15,
                speedCost=0.15,
            )
            group = rng.random()
            if group < 0.2:
                pop = int(np.exp(rng.uniform(0, np.log(50))))
            elif group < 0.4:
                pop = int(rng.integers(1000, 2001))
        elif profile == "small":
            pop = int(np.exp(rng.uniform(0, np.log(51))))
        elif profile == "boundary":
            for key, edge in EDGES.items():
                if rng.random() < 0.3:
                    cfg[key] = edge[int(rng.integers(2))]
            if rng.random() < 0.3:
                pop = int(rng.choice([1, 50, 1000, 2000]))
        elif profile == "dove":
            enabled = doves[i % len(doves)]
            k = len(enabled)
            cfg.update(value=round(rng.uniform(1, 1.8), 2), cost=round(rng.uniform(3, 6), 2))
        if k == 1:
            cfg["mutation"] = 0.0
        shares = rng.dirichlet([alpha] * k) if alpha else np.full(k, 1 / k)
        if profile == "hard":
            while min(shares) * pop < 2:
                shares = rng.dirichlet(np.ones(k))
        if profile == "dove":
            first = rng.uniform(0.5, 0.95)
            shares = np.r_[first, (1 - first) * rng.dirichlet(np.ones(k - 1))]
        quota = shares * pop
        counts = np.floor(quota).astype(int)
        counts[np.argsort(counts - quota, kind="stable")[: pop - sum(counts)]] += 1
        yield dict(cfg, population=pop, enabled=enabled, counts=counts.tolist(), profile=profile)


def prepare(split):
    ROOT.mkdir(exist_ok=True)
    rng = np.random.default_rng(411700 + list(PROTOCOL).index(split))
    jobs = [cfg for profile, n in PROTOCOL[split] for cfg in sample(rng, profile, n)]
    eligible = [i for i, cfg in enumerate(jobs) if np.count_nonzero(cfg["counts"]) > 1]
    soft = set(rng.choice(eligible, 4000, replace=False)) if split == "train" else set()
    with (ROOT / f"{split}.jsonl").open("w") as out:
        for i, cfg in enumerate(jobs):
            # Reserve a disjoint block of eleven seeds for every initial world.
            cfg.update(
                seed=10000000 * (1 + list(PROTOCOL).index(split)) + 11 * i,
                repeats=5 if i in soft else 0,
            )
            print(json.dumps(cfg), file=out)


if __name__ == "__main__":
    for split in PROTOCOL:
        prepare(split)
