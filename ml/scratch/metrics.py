"""Classification, regression, probability calibration, and clustering metrics in NumPy."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .neighbors import pairwise_distances_chunked


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int | None = None,
) -> np.ndarray:
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_pred, dtype=int).ravel()
    k = int(max(yt.max(), yp.max())) + 1 if n_classes is None else int(n_classes)
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (yt, yp), 1)
    return cm


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def precision_recall_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int | None = None,
    average: str | None = "macro",
):
    cm = confusion_matrix(y_true, y_pred, n_classes)
    support = cm.sum(axis=1)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    if average is None:
        return prec, rec, f1, support
    if average == "macro":
        return float(prec.mean()), float(rec.mean()), float(f1.mean())
    if average == "weighted":
        total = support.sum()
        w = support / total if total else np.ones(len(support)) / len(support)
        return float((prec * w).sum()), float((rec * w).sum()), float((f1 * w).sum())
    raise ValueError(f"Unsupported average: {average}")


def _binary_auc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_bin == 1]
    neg = scores[y_bin == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]), method="average")
    pos_rank_sum = float(ranks[: len(pos)].sum())
    n_pos, n_neg = len(pos), len(neg)
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_auc_ovr(
    y_true: np.ndarray,
    proba: np.ndarray,
    n_classes: int | None = None,
) -> float:
    yt = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(proba, dtype=float)
    k = p.shape[1] if n_classes is None else int(n_classes)
    aucs = []
    for c in range(k):
        y_bin = (yt == c).astype(int)
        if y_bin.sum() == 0 or (1 - y_bin).sum() == 0:
            continue
        aucs.append(_binary_auc(y_bin, p[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float((diff**2).mean())


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.abs(diff).mean())


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ss_res = float(((yt - yp) ** 2).sum())
    ss_tot = float(((yt - yt.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def brier_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Multiclass Brier score matching Flock's dominance evaluation."""
    yt = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(proba, dtype=float)
    truth = np.eye(p.shape[1])[yt]
    return float(np.mean(((p - truth) ** 2).sum(axis=1)))


def expected_calibration_error(
    y_true: np.ndarray,
    proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Top-label expected calibration error over equal-width confidence bins."""
    yt = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(proba, dtype=float)
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == yt).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    signed_err = correct - conf
    return float(np.abs(np.bincount(bins, weights=signed_err, minlength=n_bins)).sum() / len(yt))


def inertia(x: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> float:
    arr = np.asarray(x, dtype=float)
    lab = np.asarray(labels, dtype=int)
    cent = np.asarray(centroids, dtype=float)
    return float(((arr - cent[lab]) ** 2).sum())


def silhouette_score(x: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette coefficient using chunked Euclidean distances."""
    arr = np.asarray(x, dtype=float)
    lab = np.asarray(labels)
    unique = np.unique(lab)
    if len(unique) < 2:
        return float("nan")
    dists = pairwise_distances_chunked(arr, arr)
    np.fill_diagonal(dists, 0.0)
    scores = np.zeros(len(arr), dtype=float)
    for i in range(len(arr)):
        same = lab == lab[i]
        n_same = int(same.sum()) - 1
        if n_same <= 0:
            scores[i] = 0.0
            continue
        a = float(dists[i, same].sum() / n_same)
        b = float("inf")
        for c in unique:
            if c == lab[i]:
                continue
            mask = lab == c
            if mask.any():
                b = min(b, float(dists[i, mask].mean()))
        scores[i] = 0.0 if not np.isfinite(b) else (b - a) / max(a, b)
    return float(scores.mean())
