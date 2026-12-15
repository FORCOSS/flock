"use strict";
const assert = require("node:assert/strict");
const model = require("./.cache/frozen.json");
const [examples, expected, selected] = require("./.cache/long-parity.json");
const { forecast } = require("../src/dominance.js");
let error = 0;
examples.forEach((row, i) => {
  const { scores, choices } = forecast(model, row);
  scores.forEach((p, j) => {
    error = Math.max(error, Math.abs(p - expected[i][j]));
    assert.equal(choices.includes(j), selected[i][j]);
  });
});
console.log("Worlds checked", examples.length, "maximum probability difference", error);
assert.ok(error < 1e-10);
