"""From-scratch NumPy linear regression, Ridge, Lasso, and OvR logistic regression."""

from __future__ import annotations

import numpy as np


class LinearRegression:
    """Ordinary least squares via Moore-Penrose pseudoinverse."""

    def __init__(self, fit_intercept: bool = True) -> None:
        self.fit_intercept = fit_intercept
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> LinearRegression:
        arr = np.asarray(x, dtype=float)
        target = np.asarray(y, dtype=float).ravel()
        if self.fit_intercept:
            design = np.hstack([arr, np.ones((len(arr), 1))])
            params = np.linalg.pinv(design) @ target
            self.coef_ = params[:-1]
            self.intercept_ = float(params[-1])
        else:
            self.coef_ = np.linalg.pinv(arr) @ target
            self.intercept_ = 0.0
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float) @ self.coef_ + self.intercept_


class Ridge:
    """Closed-form L2-regularized regression without penalizing the intercept."""

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True) -> None:
        self.alpha = float(alpha)
        self.fit_intercept = fit_intercept
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> Ridge:
        arr = np.asarray(x, dtype=float)
        target = np.asarray(y, dtype=float).ravel()
        d = arr.shape[1]
        if self.fit_intercept:
            x_mean = arr.mean(axis=0)
            y_mean = float(target.mean())
            xc = arr - x_mean
            yc = target - y_mean
            self.coef_ = np.linalg.solve(xc.T @ xc + self.alpha * np.eye(d), xc.T @ yc)
            self.intercept_ = float(y_mean - x_mean @ self.coef_)
        else:
            self.coef_ = np.linalg.solve(arr.T @ arr + self.alpha * np.eye(d), arr.T @ target)
            self.intercept_ = 0.0
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float) @ self.coef_ + self.intercept_


class Lasso:
    """Coordinate-descent L1-regularized regression matching sklearn's 1/(2n) loss scaling."""

    def __init__(
        self,
        alpha: float = 0.1,
        max_iter: int = 1000,
        tol: float = 1e-6,
        fit_intercept: bool = True,
    ) -> None:
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.fit_intercept = fit_intercept
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    @staticmethod
    def _soft_threshold(rho: float, lam: float) -> float:
        if rho > lam:
            return rho - lam
        if rho < -lam:
            return rho + lam
        return 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> Lasso:
        arr = np.asarray(x, dtype=float)
        target = np.asarray(y, dtype=float).ravel()
        n, d = arr.shape
        if self.fit_intercept:
            x_mean = arr.mean(axis=0)
            y_mean = float(target.mean())
            xc = arr - x_mean
            yc = target - y_mean
        else:
            x_mean = np.zeros(d)
            y_mean = 0.0
            xc = arr
            yc = target

        w = np.zeros(d, dtype=float)
        col_norm_sq = (xc**2).sum(axis=0)
        gram = xc.T @ xc
        xty = xc.T @ yc
        lam = self.alpha * n

        for _ in range(self.max_iter):
            max_delta = 0.0
            for j in range(d):
                if col_norm_sq[j] < 1e-12:
                    continue
                rho = float(xty[j] - gram[j] @ w + col_norm_sq[j] * w[j])
                w_new = self._soft_threshold(rho, lam) / col_norm_sq[j]
                delta = abs(w_new - w[j])
                if delta > max_delta:
                    max_delta = delta
                w[j] = w_new
            if max_delta < self.tol:
                break

        self.coef_ = w
        self.intercept_ = float(y_mean - x_mean @ w) if self.fit_intercept else 0.0
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float) @ self.coef_ + self.intercept_


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class LogisticRegressionBinary:
    """Binary logistic regression with L2 penalty trained by batch gradient descent."""

    def __init__(self, lr: float = 0.2, max_iter: int = 500, l2: float = 1e-3) -> None:
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.l2 = float(l2)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> LogisticRegressionBinary:
        arr = np.asarray(x, dtype=float)
        target = np.asarray(y, dtype=float).ravel()
        n, d = arr.shape
        w = np.zeros(d, dtype=float)
        b = 0.0
        for _ in range(self.max_iter):
            p = _sigmoid(arr @ w + b)
            err = p - target
            w -= self.lr * ((arr.T @ err) / n + self.l2 * w)
            b -= self.lr * float(err.mean())
        self.coef_ = w
        self.intercept_ = b
        return self

    def predict_proba1(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(np.asarray(x, dtype=float) @ self.coef_ + self.intercept_)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.predict_proba1(x) >= 0.5).astype(int)


class LogisticRegressionOvR:
    """One-vs-rest multiclass logistic regression."""

    def __init__(self, lr: float = 0.2, max_iter: int = 500, l2: float = 1e-3) -> None:
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.l2 = float(l2)
        self.classes_: np.ndarray | None = None
        self.models_: list[LogisticRegressionBinary] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> LogisticRegressionOvR:
        arr = np.asarray(x, dtype=float)
        labels = np.asarray(y).ravel()
        self.classes_ = np.unique(labels)
        self.models_ = []
        for cls in self.classes_:
            clf = LogisticRegressionBinary(self.lr, self.max_iter, self.l2)
            clf.fit(arr, (labels == cls).astype(int))
            self.models_.append(clf)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        scores = np.column_stack([clf.predict_proba1(x) for clf in self.models_])
        scores = np.clip(scores, 1e-12, 1.0 - 1e-12)
        return scores / scores.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(x)
        return self.classes_[proba.argmax(axis=1)]
