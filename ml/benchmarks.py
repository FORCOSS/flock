"""Optional comparisons on training worlds only. No changes to the shipped models."""
import json

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, root_mean_squared_error
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from train import CACHE, competitive, pairs


def compare(train, validation):
    x, z, y, gain = pairs(train)
    xv, zv, yv, observed = pairs(validation)
    for model in [LinearRegression(), Ridge(alpha=1), Lasso(alpha=0.01)]:
        prediction = model.fit(z, gain).predict(zv)
        print(type(model).__name__, "payoff RMSE", round(root_mean_squared_error(observed, prediction), 4))
    # Limit kernel training cost without splitting encounter rows across partitions.
    subset = np.random.default_rng(42).choice(len(y), min(len(y), 5000), replace=False)
    for model in [OneVsRestClassifier(LogisticRegression()), KNeighborsClassifier(15),
                  SVC(kernel="linear"), SVC(kernel="rbf")]:
        pipeline = make_pipeline(StandardScaler(), model)
        pipeline.fit(x[subset], y[subset])
        print(str(model), "outcome accuracy", round(accuracy_score(yv, pipeline.predict(xv)), 4))

    for key in ["start", "early"]:
        a, b, _ = competitive(train, key)
        av, bv, mask = competitive(validation, key)
        for estimator in [OneVsRestClassifier(LogisticRegression()), KNeighborsClassifier(25)]:
            pipeline = make_pipeline(StandardScaler(), estimator).fit(a, b)
            score = pipeline.predict_proba(av)
            result = np.where(mask, score, -1).argmax(axis=1)
            print(key, str(estimator), "accuracy", round(accuracy_score(bv, result), 4))

    paths = StandardScaler().fit_transform([r["path"] for r in train if r["path"]])
    pca = PCA(n_components=2).fit(paths)
    labels = DBSCAN(eps=0.9, min_samples=10).fit_predict(paths)
    print("PCA variance captured", round(pca.explained_variance_ratio_.sum(), 4))
    print("DBSCAN groups", len(set(labels) - {-1}), "noise fraction", round(np.mean(labels == -1), 4))


if __name__ == "__main__":
    with (CACHE / "worlds.jsonl").open() as file:
        rows = [json.loads(next(file)) for _ in range(4000)]
    with threadpool_limits(limits=1):
        compare(rows[:3200], rows[3200:])
