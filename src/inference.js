"use strict";

const Inference = (() => {
  const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);
  const normalize = (xs) => {
    const sum = xs.reduce((a, b) => a + b, 0);
    return xs.map((x) => x / sum);
  };
  function softmax(values) {
    const max = Math.max(...values);
    return normalize(values.map((x) => Math.exp(x - max)));
  }
  function scale(model, x) {
    return x.map((v, i) => (v - model.mean[i]) / model.scale[i]);
  }
  function walk(node, x) {
    // scikit-learn evaluates splits on single-precision inputs.
    while (Array.isArray(node) && node.length === 4) {
      const [index, threshold, left, right] = node;
      node = Math.fround(x[index]) <= threshold ? left : right;
    }
    return node;
  }
  function forecast(model, x) {
    let h = scale(model, x);
    for (const [w, b] of model.layers) {
      const z = w.map((row, i) => dot(row, h) + b[i]);
      h = w.length === 5 ? softmax(z) : z.map((v) => Math.max(0, v));
    }
    const logits = model.prior.slice();
    for (const round of model.rounds) {
      round.forEach((root, i) => (logits[i] += model.rate * walk(root, x)));
    }
    return normalize(softmax(logits).map((p, i) => (x[i] ? p + h[i] : 0)));
  }
  function cluster(model, x) {
    const z = scale(model, x);
    const distances = model.centers.map((center) => center.reduce((s, v, i) => s + (v - z[i]) ** 2, 0));
    return distances.indexOf(Math.min(...distances));
  }
  return { forecast, cluster, walk, dot };
})();
if (typeof module !== "undefined") module.exports = Inference;
