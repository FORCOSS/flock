"""Rebuild Flock's four offline experiments using synthetic runs only."""
import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "ml/.cache"


def data():
    CACHE.mkdir(exist_ok=True)
    file = CACHE / "worlds.jsonl"
    with file.open("w") as out:
        subprocess.run(["node", "ml/generate.cjs"], cwd=ROOT, stdout=out, check=True)
    with file.open() as stream:
        rows = [json.loads(line) for line in stream]
    assert [r["id"] for r in rows] == list(range(5000))
    return rows[:4000], rows[4000:]


def tree(estimator, index=0):
    """Nested feature/threshold/left/right nodes. Class leaves hold frequencies."""
    t = estimator.tree_
    if t.children_left[index] < 0:
        values = t.value[index, 0]
        if len(values) == 1:
            return float(values[0])
        return (values / values.sum()).tolist()
    return [int(t.feature[index]), float(t.threshold[index]),
            tree(estimator, t.children_left[index]), tree(estimator, t.children_right[index])]


def pairs(rows):
    x, z, y, gain = zip(*(item for row in rows for item in row["pairs"]))
    return tuple(map(np.asarray, (x, z, y, gain)))


def encounters(train, test, models, metrics, parity):
    x, z, y, gain = pairs(train)
    xt, zt, yt, actual = pairs(test)
    classifier = DecisionTreeClassifier(max_depth=12, min_samples_leaf=90, random_state=11).fit(x, y)
    reg = Ridge(alpha=1, fit_intercept=False).fit(z, gain)
    pred = reg.predict(zt)
    probs = classifier.predict_proba(xt)
    models["outcome"] = tree(classifier)
    models["payoff"] = reg.coef_.tolist()
    metrics["encounters"] = dict(train=len(y), test=len(yt),
        accuracy=accuracy_score(yt, probs.argmax(axis=1)),
        mae=mean_absolute_error(actual, pred), rmse=root_mean_squared_error(actual, pred),
        r2=r2_score(actual, pred))
    parity["encounters"] = [xt.tolist(), zt.tolist(), probs.tolist(), pred.tolist()]


def competitive(rows, key):
    valid = [r for r in rows if r["winner"] is not None and sum(r["mask"]) > 1]
    return (np.asarray([r[key] for r in valid]), np.asarray([r["winner"] for r in valid]),
            np.asarray([r["mask"] for r in valid]))


def forecast(train, test, key, models, metrics, parity):
    x, y, _ = competitive(train, key)
    xt, yt, mask = competitive(test, key)
    scale = StandardScaler().fit(x)
    net = MLPClassifier(hidden_layer_sizes=(32,), early_stopping=True, max_iter=300,
                        random_state=12, learning_rate_init=0.005, n_iter_no_change=18)
    net.fit(scale.transform(x), y)
    boost = GradientBoostingClassifier(n_estimators=40, learning_rate=0.1, max_depth=2,
                                       min_samples_leaf=10, random_state=33).fit(x, y)
    scores = (net.predict_proba(scale.transform(xt)) + boost.predict_proba(xt)) * mask
    scores /= scores.sum(axis=1, keepdims=True)
    models[key] = dict(mean=scale.mean_.tolist(), scale=scale.scale_.tolist(),
        layers=[[w.T.tolist(), b.tolist()] for w, b in zip(net.coefs_, net.intercepts_)],
        prior=np.log(boost.init_.class_prior_).tolist(), rate=boost.learning_rate,
        rounds=[[tree(t) for t in group] for group in boost.estimators_])
    truth = np.eye(5)[yt]
    shares = xt[:, 5:10] if key == "start" else xt[:, 15:20]
    metrics[key] = dict(train=len(y), test=len(yt), accuracy=accuracy_score(yt, scores.argmax(axis=1)),
        share_baseline=accuracy_score(yt, shares.argmax(axis=1)),
        brier=float(np.mean(((truth - scores) ** 2).sum(axis=1))))
    parity[key] = [xt.tolist(), scores.tolist()]


def trajectories(train, test, models, metrics, parity):
    x, xt = [np.asarray([r["path"] for r in rows if r["path"]]) for rows in (train, test)]
    scale = StandardScaler().fit(x)
    km = KMeans(n_clusters=4, random_state=12, n_init=15).fit(scale.transform(x))
    labels = km.predict(scale.transform(xt))
    models["path"] = dict(mean=scale.mean_.tolist(), scale=scale.scale_.tolist(),
        centers=km.cluster_centers_.tolist(),
        profiles=scale.inverse_transform(km.cluster_centers_).tolist())
    metrics["path"] = dict(train=len(x), test=len(xt),
        silhouette=silhouette_score(scale.transform(xt), labels),
        counts=np.bincount(labels).tolist())
    parity["path"] = [xt.tolist(), labels.tolist()]


def main():
    train, test = data()
    models, metrics, parity = {}, {}, {}
    encounters(train, test, models, metrics, parity)
    for key in ["start", "early"]:
        forecast(train, test, key, models, metrics, parity)
    trajectories(train, test, models, metrics, parity)
    print(json.dumps(metrics, indent=2))
    # Verify the serialized representation against every held-out prediction.
    with (CACHE / "parity.json").open("w") as file:
        json.dump([models, parity], file, allow_nan=False)
    subprocess.run(["node", "ml/check.cjs"], cwd=ROOT, check=True)
    output = json.dumps(models, separators=(",", ":"), allow_nan=False)
    (ROOT / "src/trained.js").write_text(
        "// Generated by ml/train.py from synthetic Flock worlds.\n"
        f"const Trained = {output};\n"
        'if (typeof module !== "undefined") module.exports = Trained;\n')
    (ROOT / "ml/metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
