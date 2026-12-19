"""Feature scaling, encoding, and leakage-free grouped splitting."""

from __future__ import annotations

import numpy as np


class StandardScaler:
    """Zero-mean, unit-variance feature standardization."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> StandardScaler:
        arr = np.asarray(x, dtype=float)
        self.mean_ = arr.mean(axis=0)
        scale = arr.std(axis=0)
        self.scale_ = np.where(scale < 1e-12, 1.0, scale)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform.")
        return (np.asarray(x, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler must be fitted before inverse_transform.")
        return np.asarray(z, dtype=float) * self.scale_ + self.mean_


def one_hot(y: np.ndarray, n_classes: int | None = None) -> np.ndarray:
    """One-hot encode integer class indices."""
    labels = np.asarray(y, dtype=int).ravel()
    k = int(labels.max()) + 1 if n_classes is None else n_classes
    out = np.zeros((len(labels), k), dtype=float)
    out[np.arange(len(labels)), labels] = 1.0
    return out


def grouped_train_test_split(
    groups: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split row indices by group ID so encounters from one world never leak across splits."""
    g = np.asarray(groups)
    unique_groups = np.unique(g)
    if len(unique_groups) < 2:
        raise ValueError("Need at least two distinct groups for a grouped split.")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_groups)
    n_test = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * test_size))))
    test_groups = set(shuffled[:n_test].tolist())
    test_mask = np.isin(g, list(test_groups))
    return np.flatnonzero(~test_mask), np.flatnonzero(test_mask)
