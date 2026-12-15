"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { World, types } = require("../src/model.js");
const Lab = require("../src/lab.js");
const f = require("../src/features.js");

test("forecast windows close at day zero and day five without peeking or drawing random numbers", () => {
  const w = new World(),
    control = new World(),
    history = [w.census()];
  let start, early;
  for (let d = 0; d <= 20; d++) {
    const report = Lab.analyze(w.config, history, w.routes());
    if (!d) start = report.start;
    if (d === 5) early = report.early;
    assert.deepEqual(report.start, start);
    assert.deepEqual(report.early, d < 5 ? null : early);
    assert.equal(Boolean(report.profile), d >= 20);
    assert.equal(Boolean(report.actual), d >= 20);
    if (d === 20) assert.deepEqual(report.leaders, ["Retaliator"]);
    assert.deepEqual(w.step(), control.step());
    history.push(w.census());
  }
});

test("all enabled subsets have finite normalized scores and no disabled predictions", () => {
  for (let mask = 1; mask < 32; mask++) {
    const enabled = types.filter((t, i) => mask & (1 << i));
    const w = new World({ enabled, population: 12, resources: 4, seed: 0, mix: "random" });
    const history = [w.census()];
    for (let i = 0; i < 5; i++) {
      w.step();
      history.push(w.census());
    }
    const report = Lab.analyze(w.config, history, w.routes());
    for (const scores of [report.start, report.early]) {
      assert.ok(Math.abs(scores.reduce((a, b) => a + b) - 1) < 1e-10);
      scores.forEach((v, i) => assert.ok(enabled.includes(types[i]) ? v > 0 : v === 0));
    }
  }
});

test("matchup omits actions, payoff and seed, ridge uses only the choices and pre-fight odds", () => {
  const a = { type: "Hawk", size: 1, energy: 100 },
    b = { type: "Hawk", size: 1 };
  assert.deepEqual(f.matchup(a, b), [1, 1, 1, 0.5]);
  assert.deepEqual(f.payoff(a, b, { value: 2, cost: 4 }), [0, 0, 1, 2]);
  const w = new World({ population: 2, resources: 1, enabled: ["Hawk"] });
  const prediction = Lab.nextPair(w.config, w.routes());
  assert.deepEqual([prediction.a.id, prediction.b.id], w.step().events[0].ids);
  assert.ok(Number.isFinite(prediction.gain));
  assert.equal(prediction.scores.length, 3);
  assert.equal(Lab.nextPair(w.config, []), null);
});

test("leader inputs ignore the seed, expose range warnings and preserve ties", () => {
  const w = new World({ population: 200, resources: 100 });
  const rows = Array(21).fill(w.census());
  assert.deepEqual(f.leader(w.config, rows, 0), f.leader({ ...w.config, seed: 99 }, rows, 0));
  const result = Lab.analyze(w.config, rows, []);
  assert.ok(result.outside);
  assert.deepEqual(result.leaders, types);
});
