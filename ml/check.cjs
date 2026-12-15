"use strict";
const assert = require("node:assert/strict");
const [models, expected] = require("./.cache/parity.json");
const { forecast, cluster, walk, dot } = require("../src/inference.js");
function close(a, b) {
  assert.ok(Math.abs(a - b) < 1e-8, `Mismatch: ${a} vs ${b}`);
}
for (const key of ["start", "early"]) {
  const [inputs, scores] = expected[key];
  inputs.forEach((x, i) => forecast(models[key], x).forEach((v, j) => close(v, scores[i][j])));
}
const [inputs, actions, probs, payoffs] = expected.encounters;
inputs.forEach((x, i) => {
  walk(models.outcome, x).forEach((v, j) => close(v, probs[i][j]));
  close(dot(models.payoff, actions[i]), payoffs[i]);
});
const [paths, labels] = expected.path;
paths.forEach((x, i) => assert.equal(cluster(models.path, x), labels[i]));
console.log("Python and JavaScript agree on every held-out prediction.");
