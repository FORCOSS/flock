"""From-scratch NumPy PCA (SVD) and k-means++ clustering."""

from __future__ import annotations

import numpy as np

from .neighbors import pairwise_distances_chunked


class PCA:
    """Principal component analysis via thin SVD."""

    def __init__(self, n_components: int | None = None) -> None:
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> PCA:
        arr = np.asarray(x, dtype=float)
        self.mean_ = arr.mean(axis=0)
        centered = arr - self.mean_
        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        var = (singular_values**2) / max(len(arr) - 1, 1)
        total_var = float(var.sum())
        ratio = var / total_var if total_var > 0 else np.zeros_like(var)
        k = self.n_components or len(var)
        self.components_ = vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        return self

    def transform(self, x: np.ndarray, n_components: int | None = None) -> np.ndarray:
        k = n_components or len(self.components_)
        return (np.asarray(x, dtype=float) - self.mean_) @ self.components_[:k].T

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        arr = np.asarray(z, dtype=float)
        return arr @ self.components_[: arr.shape[1]] + self.mean_


class KMeans:
    """Lloyd's algorithm with k-means++ initialization and empty-cluster reseeding."""

    def __init__(
        self,
        n_clusters: int = 4,
        n_init: int = 15,
        max_iter: int = 300,
        tol: float = 1e-6,
        seed: int = 42,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.seed = int(seed)
        self.centroids_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = float("inf")

    def _init_plus_plus(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(x)
        centers = [x[rng.integers(n)]]
        for _ in range(1, self.n_clusters):
            d = pairwise_distances_chunked(x, np.asarray(centers))
            d2 = d.min(axis=1) ** 2
            total = float(d2.sum())
            if total <= 0.0:
                centers.append(x[rng.integers(n)])
            else:
                centers.append(x[rng.choice(n, p=d2 / total)])
        return np.asarray(centers, dtype=float)

    def _run_once(
        self,
        x: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        centers = self._init_plus_plus(x, rng)
        labels = np.zeros(len(x), dtype=int)
        for _ in range(self.max_iter):
            dists = pairwise_distances_chunked(x, centers)
            new_labels = dists.argmin(axis=1)
            new_centers = centers.copy()
            for c in range(self.n_clusters):
                mask = new_labels == c
                if not mask.any():
                    farthest = int(dists.min(axis=1).argmax())
                    new_centers[c] = x[farthest]
                    new_labels[farthest] = c
                else:
                    new_centers[c] = x[mask].mean(axis=0)
            shift = float(np.abs(new_centers - centers).max())
            centers, labels = new_centers, new_labels
            if shift < self.tol:
                break
        sse = float(((x - centers[labels]) ** 2).sum())
        return centers, labels, sse

    def fit(self, x: np.ndarray) -> KMeans:
        arr = np.asarray(x, dtype=float)
        best: tuple[np.ndarray, np.ndarray, float] | None = None
        for run in range(self.n_init):
            rng = np.random.default_rng([self.seed, run])
            candidate = self._run_once(arr, rng)
            if best is None or candidate[2] < best[2]:
                best = candidate
        self.centroids_, self.labels_, self.inertia_ = best
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        dists = pairwise_distances_chunked(np.asarray(x, dtype=float), self.centroids_)
        return dists.argmin(axis=1)

    def fit_predict(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).labels_
