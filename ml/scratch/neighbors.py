"""Chunked pairwise distances and k-nearest-neighbor models in NumPy."""

from __future__ import annotations

import numpy as np


def pairwise_distances_chunked(
    x_query: np.ndarray,
    x_ref: np.ndarray,
    chunk_size: int = 1000,
) -> np.ndarray:
    """Compute Euclidean distances without materializing an (n_query, n_ref, d) tensor."""
    xq = np.asarray(x_query, dtype=float)
    xr = np.asarray(x_ref, dtype=float)
    q_sq = (xq**2).sum(axis=1)
    r_sq = (xr**2).sum(axis=1)
    out = np.empty((len(xq), len(xr)), dtype=float)
    for start in range(0, len(xq), chunk_size):
        end = min(start + chunk_size, len(xq))
        d2 = q_sq[start:end, None] + r_sq[None, :] - 2.0 * (xq[start:end] @ xr.T)
        np.maximum(d2, 0.0, out=d2)
        out[start:end] = np.sqrt(d2)
    return out


class KNNClassifier:
    """Exact Euclidean k-NN classifier using chunked distance blocks."""

    def __init__(self, k: int = 5, chunk_size: int = 1000) -> None:
        self.k = int(k)
        self.chunk_size = int(chunk_size)
        self.x_: np.ndarray | None = None
        self.y_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> KNNClassifier:
        self.x_ = np.asarray(x, dtype=float)
        raw_y = np.asarray(y).ravel()
        self.classes_, self.y_ = np.unique(raw_y, return_inverse=True)
        return self

    def _votes(self, x: np.ndarray) -> np.ndarray:
        xq = np.asarray(x, dtype=float)
        k = min(self.k, len(self.x_))
        n_classes = len(self.classes_)
        votes = np.zeros((len(xq), n_classes), dtype=float)
        for start in range(0, len(xq), self.chunk_size):
            end = min(start + self.chunk_size, len(xq))
            dists = pairwise_distances_chunked(xq[start:end], self.x_, chunk_size=self.chunk_size)
            nn = np.argpartition(dists, k - 1, axis=1)[:, :k]
            labels = self.y_[nn]
            for c in range(n_classes):
                votes[start:end, c] = (labels == c).sum(axis=1)
        return votes

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        k = min(self.k, len(self.x_))
        return self._votes(x) / k

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[self._votes(x).argmax(axis=1)]


class KNNRegressor:
    """Exact Euclidean k-NN regressor using chunked distance blocks."""

    def __init__(self, k: int = 5, chunk_size: int = 1000) -> None:
        self.k = int(k)
        self.chunk_size = int(chunk_size)
        self.x_: np.ndarray | None = None
        self.y_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> KNNRegressor:
        self.x_ = np.asarray(x, dtype=float)
        self.y_ = np.asarray(y, dtype=float).ravel()
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        xq = np.asarray(x, dtype=float)
        k = min(self.k, len(self.x_))
        preds = np.empty(len(xq), dtype=float)
        for start in range(0, len(xq), self.chunk_size):
            end = min(start + self.chunk_size, len(xq))
            dists = pairwise_distances_chunked(xq[start:end], self.x_, chunk_size=self.chunk_size)
            nn = np.argpartition(dists, k - 1, axis=1)[:, :k]
            preds[start:end] = self.y_[nn].mean(axis=1)
        return preds
