"""NumPy implementation of the long-horizon probability ensemble."""

import numpy as np


def softmax(z):
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def neural(x, counts, epochs=60, hidden=128):
    """Adam on count-weighted cross entropy, with one ReLU layer."""
    rng = np.random.default_rng(0)
    width = x.shape[1]
    incoming = rng.normal(0, (2 / width) ** 0.5, (width, hidden))
    outgoing = np.zeros((hidden, 5))
    offset, intercept = np.zeros(hidden), np.zeros(5)
    params = [incoming, offset, outgoing, intercept]
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for pos in range(0, len(x), 256):
            idx = order[pos : pos + 256]
            block, target = x[idx], counts[idx]
            state = np.maximum(0, block @ incoming + offset)
            scores = softmax(state @ outgoing + intercept)
            error = (scores * target.sum(axis=1, keepdims=True) - target) / target.sum()
            propagated = (error @ outgoing.T) * (state > 0)
            gradients = [
                block.T @ propagated + 0.001 * incoming,
                propagated.sum(axis=0),
                state.T @ error + 0.001 * outgoing,
                error.sum(axis=0),
            ]
            step += 1
            for param, grad, (mean, square) in zip(params, gradients, moments):
                mean *= 0.9
                mean += 0.1 * grad
                square *= 0.999
                square += 0.001 * grad**2
                param -= (
                    0.001 * (mean / (1 - 0.9**step)) / (np.sqrt(square / (1 - 0.999**step)) + 1e-8)
                )
    return [[incoming.T.tolist(), offset.tolist()], [outgoing.T.tolist(), intercept.tolist()]]


def boundaries(column):
    distinct = np.unique(column)
    if len(distinct) <= 128:
        return (distinct[:-1] + distinct[1:]) * 0.5
    return np.unique(np.quantile(column, np.arange(1, 128) / 128))


def fit_tree(bins, residual, curvature, depth):
    """Each level aggregates all current nodes in one histogram per feature."""
    columns, n = bins.shape
    branch = np.zeros(n, dtype=np.intp)
    rows = np.arange(n)
    splits = []
    for level in range(depth):
        size = 2**level
        offset = branch * 128
        hist = np.empty((3, columns, size, 128))
        for j, col in enumerate(bins):
            keys = offset + col
            for k, weights in enumerate((residual, curvature, None)):
                hist[k, j] = np.bincount(keys, weights, minlength=size * 128).reshape(size, 128)
        left = hist.cumsum(axis=-1)
        total = left[..., -1:]
        right = total - left

        def merit(stats):
            return stats[0] ** 2 / (stats[1] + 1)

        gain = merit(left) + merit(right) - merit(total)
        gain[(left[2] < 20) | (right[2] < 20)] = -np.inf
        choices = gain.transpose(1, 0, 2).reshape(size, -1)
        feature, cut = np.divmod(choices.argmax(axis=1), 128)
        valid = choices.max(axis=1) > 1e-12
        splits.extend(zip(np.where(valid, feature, -1).tolist(), cut.tolist()))
        go_right = valid[branch] & (bins[feature[branch], rows] > cut[branch])
        branch = branch * 2 + go_right
    numer = np.bincount(branch, residual, minlength=2**depth)
    denom = np.bincount(branch, curvature, minlength=2**depth)
    leaf = 0.1 * numer / (1 + denom)
    return [splits, leaf.tolist()], leaf[branch]


def boosting(x, counts, rounds=150, depth=5):
    edges = [boundaries(col) for col in x.T]
    bins = encode(x, edges)
    prior = np.log(np.maximum(1e-12, counts.sum(axis=0) / counts.sum()))
    raw = np.tile(prior, (len(x), 1))
    trees = []
    weight = counts.sum(axis=1)
    for r in range(rounds):
        probability = softmax(raw)
        for k, p in enumerate(probability.T):
            residual = counts[:, k] - weight * p
            hessian = np.maximum(1e-12, weight * p * (1 - p))
            tree, update = fit_tree(bins, residual, hessian, depth)
            raw[:, k] += update
            trees.append(tree)
        if (r + 1) % 25 == 0:
            print(f"Boosting round {r + 1}/{rounds}", flush=True)
    return {
        "edges": [a.tolist() for a in edges],
        "prior": prior.tolist(),
        "trees": trees,
        "depth": depth,
    }


def encode(x, edges):
    return np.array(
        [np.searchsorted(cuts, col, side="right") for col, cuts in zip(x.T, edges)], dtype=np.uint8
    )


def fit(x, counts, epochs=60, rounds=150):
    center = x.mean(axis=0)
    spread = x.std(axis=0)
    spread[spread < 1e-12] = 1
    z = (x - center) / spread
    layers = neural(z, counts, epochs)
    return dict(
        mean=center.tolist(), scale=spread.tolist(), layers=layers, **boosting(z, counts, rounds)
    )


def predict(model, x):
    z = (x - model["mean"]) / model["scale"]
    (w, b), (v, a) = model["layers"]
    net = softmax(np.maximum(0, z @ np.asarray(w).T + b) @ np.asarray(v).T + a)
    bins = encode(z, model["edges"])
    raw = np.tile(model["prior"], (len(x), 1))
    for k, (nodes, leaves) in enumerate(model["trees"]):
        index = np.zeros(len(x), dtype=np.intp)
        table = np.asarray(nodes)
        for _ in range(model["depth"]):
            feature, cut = table[index].T
            right = (feature >= 0) & (bins[feature, np.arange(len(x))] > cut)
            index = 2 * index + 1 + right
        raw[:, k % 5] += np.asarray(leaves)[index - len(nodes)]
    scores = (net + softmax(raw)) * x[:, 11:16]
    return scores / scores.sum(axis=1, keepdims=True)
