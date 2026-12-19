"""Numerical parity tests comparing Flock's from-scratch NumPy ML modules against scikit-learn."""

import unittest

import numpy as np
from sklearn import datasets, metrics as skm
from sklearn.cluster import KMeans as SkKMeans
from sklearn.decomposition import PCA as SkPCA
from sklearn.linear_model import (
    Lasso as SkLasso,
    LinearRegression as SkLinReg,
    LogisticRegression as SkLogReg,
    Ridge as SkRidge,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier as SkKNNC, KNeighborsRegressor as SkKNNR
from sklearn.preprocessing import StandardScaler as SkScaler

from scratch import (
    KMeans,
    KNNClassifier,
    KNNRegressor,
    Lasso,
    LinearRegression,
    LogisticRegressionOvR,
    PCA,
    Ridge,
    StandardScaler,
    accuracy,
    brier_score,
    confusion_matrix,
    cross_val_score,
    expected_calibration_error,
    grouped_kfold,
    grouped_train_test_split,
    mae,
    precision_recall_f1,
    r2,
    rmse,
    roc_auc_ovr,
    silhouette_score,
)


class ScratchParityTests(unittest.TestCase):
    def test_standard_scaler_matches_sklearn(self):
        rng = np.random.default_rng(1)
        x = rng.normal(loc=3.0, scale=2.5, size=(120, 5))
        x[:, 2] = 7.0  # constant column must not divide by zero
        own = StandardScaler().fit_transform(x)
        ref = SkScaler().fit_transform(x)
        np.testing.assert_allclose(own, ref, atol=1e-12)

    def test_linear_and_ridge_match_sklearn(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(250, 6))
        true_w = np.array([1.5, -2.0, 0.3, 4.1, -0.7, 0.9])
        y = x @ true_w + 1.25 + rng.normal(scale=0.2, size=len(x))

        own_ols = LinearRegression().fit(x, y)
        ref_ols = SkLinReg().fit(x, y)
        np.testing.assert_allclose(own_ols.predict(x), ref_ols.predict(x), atol=1e-8)
        np.testing.assert_allclose(own_ols.coef_, ref_ols.coef_, atol=1e-8)
        self.assertAlmostEqual(own_ols.intercept_, ref_ols.intercept_, places=8)

        for fit_intercept in (True, False):
            own_ridge = Ridge(alpha=2.5, fit_intercept=fit_intercept).fit(x, y)
            ref_ridge = SkRidge(alpha=2.5, fit_intercept=fit_intercept).fit(x, y)
            np.testing.assert_allclose(own_ridge.predict(x), ref_ridge.predict(x), atol=1e-8)
            np.testing.assert_allclose(own_ridge.coef_, ref_ridge.coef_, atol=1e-8)

    def test_lasso_matches_sklearn(self):
        rng = np.random.default_rng(3)
        x = StandardScaler().fit_transform(rng.normal(size=(300, 8)))
        true_w = np.array([2.0, 0.0, -1.5, 0.0, 0.0, 0.8, 0.0, 0.0])
        y = x @ true_w - 0.4 + rng.normal(scale=0.15, size=len(x))

        own = Lasso(alpha=0.1, max_iter=2000, tol=1e-8).fit(x, y)
        ref = SkLasso(alpha=0.1, max_iter=5000, tol=1e-8).fit(x, y)
        np.testing.assert_allclose(own.coef_, ref.coef_, atol=1e-3)
        self.assertAlmostEqual(own.intercept_, ref.intercept_, places=3)
        np.testing.assert_allclose(own.predict(x), ref.predict(x), atol=1e-3)

    def test_logreg_ovr_matches_sklearn_accuracy(self):
        x, y = datasets.make_classification(
            n_samples=400, n_features=6, n_informative=4, n_redundant=0,
            n_classes=3, n_clusters_per_class=1, random_state=7,
        )
        z = StandardScaler().fit_transform(x)
        own = LogisticRegressionOvR(lr=0.25, max_iter=800, l2=1e-3).fit(z[:300], y[:300])
        ref = OneVsRestClassifier(SkLogReg(max_iter=1000)).fit(z[:300], y[:300])
        own_acc = accuracy(y[300:], own.predict(z[300:]))
        ref_acc = accuracy(y[300:], ref.predict(z[300:]))
        self.assertLess(abs(own_acc - ref_acc), 0.03)
        np.testing.assert_allclose(own.predict_proba(z[300:]).sum(axis=1), 1.0, atol=1e-12)

    def test_knn_matches_sklearn(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(180, 4))
        y_cls = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(int) + (x[:, 2] > 0.7).astype(int)
        y_reg = 2.0 * x[:, 0] - x[:, 1] + 0.3 * x[:, 3]

        own_c = KNNClassifier(k=5, chunk_size=32).fit(x[:130], y_cls[:130])
        ref_c = SkKNNC(n_neighbors=5).fit(x[:130], y_cls[:130])
        np.testing.assert_array_equal(own_c.predict(x[130:]), ref_c.predict(x[130:]))
        np.testing.assert_allclose(own_c.predict_proba(x[130:]), ref_c.predict_proba(x[130:]), atol=1e-12)

        own_r = KNNRegressor(k=7, chunk_size=32).fit(x[:130], y_reg[:130])
        ref_r = SkKNNR(n_neighbors=7).fit(x[:130], y_reg[:130])
        np.testing.assert_allclose(own_r.predict(x[130:]), ref_r.predict(x[130:]), atol=1e-12)

    def test_pca_and_kmeans_match_sklearn(self):
        x, _ = datasets.make_blobs(n_samples=240, centers=4, n_features=5, cluster_std=0.8, random_state=9)
        z = StandardScaler().fit_transform(x)

        own_pca = PCA(n_components=2).fit(z)
        ref_pca = SkPCA(n_components=2).fit(z)
        np.testing.assert_allclose(own_pca.explained_variance_ratio_, ref_pca.explained_variance_ratio_, atol=1e-10)
        # Principal axes are unique up to sign.
        np.testing.assert_allclose(np.abs(own_pca.transform(z)), np.abs(ref_pca.transform(z)), atol=1e-10)

        own_km = KMeans(n_clusters=4, n_init=15, seed=42).fit(z)
        ref_km = SkKMeans(n_clusters=4, n_init=15, random_state=42).fit(z)
        self.assertLess(abs(own_km.inertia_ - ref_km.inertia_) / ref_km.inertia_, 1e-4)
        self.assertAlmostEqual(
            silhouette_score(z, own_km.labels_),
            skm.silhouette_score(z, own_km.labels_),
            places=6,
        )

    def test_metrics_match_sklearn(self):
        rng = np.random.default_rng(11)
        y_true = rng.integers(0, 3, size=150)
        logits = rng.normal(size=(150, 3))
        logits[np.arange(150), y_true] += 1.0
        proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        y_pred = proba.argmax(axis=1)

        np.testing.assert_array_equal(confusion_matrix(y_true, y_pred, 3), skm.confusion_matrix(y_true, y_pred))
        self.assertAlmostEqual(accuracy(y_true, y_pred), skm.accuracy_score(y_true, y_pred), places=12)
        p, rec, f1 = precision_recall_f1(y_true, y_pred, 3, average="macro")
        self.assertAlmostEqual(p, skm.precision_score(y_true, y_pred, average="macro"), places=12)
        self.assertAlmostEqual(rec, skm.recall_score(y_true, y_pred, average="macro"), places=12)
        self.assertAlmostEqual(f1, skm.f1_score(y_true, y_pred, average="macro"), places=12)
        self.assertAlmostEqual(
            roc_auc_ovr(y_true, proba, 3),
            skm.roc_auc_score(y_true, proba, multi_class="ovr", average="macro"),
            places=10,
        )
        # Tied scores must match sklearn's rank-averaging behavior.
        tied_proba = np.round(proba, 1)
        tied_proba /= tied_proba.sum(axis=1, keepdims=True)
        self.assertAlmostEqual(
            roc_auc_ovr(y_true, tied_proba, 3),
            skm.roc_auc_score(y_true, tied_proba, multi_class="ovr", average="macro"),
            places=10,
        )

        yt_r = rng.normal(size=100)
        yp_r = yt_r + rng.normal(scale=0.4, size=100)
        self.assertAlmostEqual(rmse(yt_r, yp_r), skm.root_mean_squared_error(yt_r, yp_r), places=12)
        self.assertAlmostEqual(mae(yt_r, yp_r), skm.mean_absolute_error(yt_r, yp_r), places=12)
        self.assertAlmostEqual(r2(yt_r, yp_r), skm.r2_score(yt_r, yp_r), places=12)
        self.assertGreaterEqual(brier_score(y_true, proba), 0.0)
        self.assertGreaterEqual(expected_calibration_error(y_true, proba), 0.0)

    def test_grouped_split_and_cv_have_zero_leakage(self):
        groups = np.repeat(np.arange(30), 8)
        tr, te = grouped_train_test_split(groups, test_size=0.25, seed=5)
        self.assertEqual(len(set(groups[tr]) & set(groups[te])), 0)
        self.assertEqual(len(tr) + len(te), len(groups))

        folds = grouped_kfold(groups, k=5, seed=5)
        seen_val = []
        for f_tr, f_va in folds:
            self.assertEqual(len(set(groups[f_tr]) & set(groups[f_va])), 0)
            seen_val.extend(f_va.tolist())
        self.assertEqual(sorted(seen_val), list(range(len(groups))))

        rng = np.random.default_rng(12)
        x = rng.normal(size=(len(groups), 4))
        y = (x[:, 0] - x[:, 1] > 0).astype(int)
        scores = cross_val_score(lambda: LogisticRegressionOvR(lr=0.3, max_iter=200), x, y, groups, accuracy, k=5)
        self.assertEqual(scores.shape, (5,))
        self.assertGreater(scores.mean(), 0.85)


if __name__ == "__main__":
    unittest.main()
