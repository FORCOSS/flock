"""Leakage-free grouped k-fold cross-validation, learning curves, and validation curves."""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

from .preprocessing import StandardScaler


def grouped_kfold(
    groups: np.ndarray,
    k: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition indices into k folds such that no group ID crosses train and validation."""
    g = np.asarray(groups)
    unique = np.unique(g)
    if k < 2 or k > len(unique):
        raise ValueError(f"k={k} must be between 2 and number of unique groups ({len(unique)}).")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    buckets = np.array_split(shuffled, k)
    folds = []
    for bucket in buckets:
        val_mask = np.isin(g, bucket)
        folds.append((np.flatnonzero(~val_mask), np.flatnonzero(val_mask)))
    return folds


def cross_val_score(
    model_fn: Callable[[], object],
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    k: int = 5,
    scale: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """Evaluate a model factory across grouped folds with per-fold standardization."""
    arr = np.asarray(x, dtype=float)
    target = np.asarray(y)
    scores = []
    for train_idx, val_idx in grouped_kfold(groups, k=k, seed=seed):
        x_tr, x_va = arr[train_idx], arr[val_idx]
        if scale:
            scaler = StandardScaler().fit(x_tr)
            x_tr = scaler.transform(x_tr)
            x_va = scaler.transform(x_va)
        model = model_fn()
        model.fit(x_tr, target[train_idx])
        scores.append(float(metric_fn(target[val_idx], model.predict(x_va))))
    return np.asarray(scores, dtype=float)


def learning_curve(
    model_fn: Callable[[], object],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    fractions: Iterable[float] = (0.1, 0.25, 0.5, 0.75, 1.0),
    scale: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure train and validation scores as training sample size grows."""
    x_tr_all = np.asarray(x_train, dtype=float)
    y_tr_all = np.asarray(y_train)
    x_va_all = np.asarray(x_val, dtype=float)
    y_va_all = np.asarray(y_val)
    order = np.random.default_rng(seed).permutation(len(x_tr_all))

    sizes, train_scores, val_scores = [], [], []
    for frac in fractions:
        n = max(10, int(round(len(x_tr_all) * float(frac))))
        idx = order[:n]
        x_tr, y_tr = x_tr_all[idx], y_tr_all[idx]
        x_va = x_va_all
        if scale:
            scaler = StandardScaler().fit(x_tr)
            x_tr = scaler.transform(x_tr)
            x_va = scaler.transform(x_va)
        model = model_fn()
        model.fit(x_tr, y_tr)
        sizes.append(n)
        train_scores.append(float(metric_fn(y_tr, model.predict(x_tr))))
        val_scores.append(float(metric_fn(y_va_all, model.predict(x_va))))
    return np.asarray(sizes), np.asarray(train_scores), np.asarray(val_scores)


def validation_curve(
    model_fn_of_param: Callable[[float], object],
    param_values: Iterable[float],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep a hyperparameter and return train/validation scores."""
    x_tr = np.asarray(x_train, dtype=float)
    y_tr = np.asarray(y_train)
    x_va = np.asarray(x_val, dtype=float)
    y_va = np.asarray(y_val)
    if scale:
        scaler = StandardScaler().fit(x_tr)
        x_tr = scaler.transform(x_tr)
        x_va = scaler.transform(x_va)

    values = list(param_values)
    train_scores, val_scores = [], []
    for val in values:
        model = model_fn_of_param(val)
        model.fit(x_tr, y_tr)
        train_scores.append(float(metric_fn(y_tr, model.predict(x_tr))))
        val_scores.append(float(metric_fn(y_va, model.predict(x_va))))
    return np.asarray(values, dtype=float), np.asarray(train_scores), np.asarray(val_scores)
