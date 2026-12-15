"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
const { World, types } = require("../src/model.js");
const { initial, forecast, result } = require("../src/dominance.js");
const { run, continueFrom } = require("../ml/rollout.cjs");
const model = require("../src/long-model.js");

test("64 starting inputs include spatial statistics and both directions of ownership", () => {
  const w = new World({ enabled: ["Dove", "Bourgeois"], population: 2, resources: 50 });
  Object.assign(w.birds[0], { x: 0, y: 0, speed: 0.5, size: 1 });
  Object.assign(w.birds[1], { x: 1, y: 0, speed: 1.5, size: 1 });
  const x = initial(w);
  assert.equal(x.length, 64);
  assert.deepEqual(x.slice(11, 22), [1, 0, 1, 0, 0, 2, 0.5, 0, 0.5, 0, 0]);
  assert.deepEqual(x.slice(29, 35), [1, 0, 0.5, 0, Math.sqrt(2), 0]);
  assert.deepEqual(x.slice(-5), [0.25, 0, 1.75, 0, 0]);
  w.step();
  assert.throws(() => initial(w), /day zero/);
});

test("long-run scores use only starting birds and always respect strategy selection", () => {
  for (let mask = 1; mask < 32; mask++) {
    const enabled = types.filter((t, i) => mask & (1 << i));
    const cfg = { enabled, population: 32, resources: 50, days: 80, seed: mask };
    const world = new World(cfg),
      control = new World(cfg);
    const x = initial(world);
    const report = forecast(model, x);
    assert.deepEqual(report, forecast(model, x));
    assert.deepEqual(world.step(), control.step());
    assert.ok(Math.abs(report.scores.reduce((a, b) => a + b) - 1) < 1e-12);
    assert.ok(report.choices.length >= 1 && report.choices.length <= Math.min(enabled.length, 2));
    assert.equal(report.choices[0], report.scores.indexOf(Math.max(...report.scores)));
    assert.ok(report.choices.every((i) => enabled.includes(types[i])));
    report.scores.forEach((v, i) => assert.ok(enabled.includes(types[i]) ? v > 0 : v === 0));
  }
});

test("labels use mean daily shares, including both endpoints and excluding later days", () => {
  const history = Array.from({ length: 82 }, (_, day) => ({
    day,
    total: day === 80 ? 1000 : 10,
    counts: {
      Dove: day === 80 ? 0 : 6,
      Hawk: day === 80 ? 1000 : 4,
      Bourgeois: 0,
      Retaliator: 0,
      Assessor: 0,
    },
  }));
  assert.equal(result(history.slice(0, 80), 80), null);
  const actual = result(history, 80);
  assert.equal(actual.winner, 0);
  assert.ok(Math.abs(actual.shares[0] - 0.54) < 1e-12);
  assert.deepEqual(result(history.slice(0, 81), 80), actual);
});

test("batch labels agree with the interactive engine, even under capacity pressure", () => {
  for (const cfg of [
    { days: 80, population: 27, resources: 5 },
    {
      days: 110,
      seed: 1,
      resources: 50,
      threshold: 2.73,
      mutation: 0.1,
      sizeCost: 0.05,
      speedCost: 0.28,
      sizeNoise: 0.15,
      speedNoise: 0.05,
    },
    { days: 200, population: 1, resources: 50, capacity: 45, value: 4, seed: 7 },
    { days: 80, population: 2000, resources: 300, cost: 6, seed: 500, counts: [1, 499, 1000, 250, 250] },
  ]) {
    const live = new World(cfg),
      batch = new World(cfg);
    const history = [live.census()];
    for (let i = 0; i < cfg.days; i++) {
      live.step();
      batch.batchDay();
      history.push(live.census());
      assert.deepEqual(live.census(), batch.census());
    }
    assert.deepEqual(live.birds, batch.birds);
    assert.equal(result(history, cfg.days).winner, run({ ...cfg, repeats: 0 })[0]);
  }
});

test("continuations preserve observed state but draw fresh food and leave parents unchanged", () => {
  const w = new World({ population: 20, resources: 50, seed: 4 });
  for (let d = 0; d < 5; d++) w.batchDay();
  const before = structuredClone(w.birds);
  const fork = continueFrom(w, 14);
  assert.equal(fork.day, 5);
  assert.deepEqual(fork.birds, before);
  assert.notDeepEqual(fork.food, w.food);
  fork.batchDay();
  assert.deepEqual(w.birds, before);
});

test("parameter validation covers all evolution controls", () => {
  for (const cfg of [
    { days: 79 },
    { days: 201 },
    { days: 80.5 },
    { threshold: 1.9 },
    { speedNoise: 0 },
    { sizeNoise: 0.21 },
    { sizeCost: 0.31 },
    { speedCost: Infinity },
    { counts: [2, 3] },
  ])
    assert.throws(() => new World(cfg), RangeError);
});

test("the published model matches the frozen payload and test cohorts", () => {
  const { createHash } = require("node:crypto");
  const report = require("../ml/long-metrics.json");
  const text = require("node:fs").readFileSync(require.resolve("../src/long-model.js"), "utf8");
  const payload = text.match(/^const LongModel = (.+);$/m)[1];
  assert.equal(createHash("sha256").update(payload).digest("hex"), report.model_sha256);
  assert.equal(model.mean.length, 64);
  assert.equal(model.layers[0][0].length, 128);
  assert.equal(model.trees.length, 750);
  assert.equal(model.depth, 5);
  assert.equal(
    report.natural.n,
    [2, 3, 4, 5].reduce((n, k) => n + report["present_" + k].n, 0),
  );
  assert.ok(report.natural.set_coverage >= report.natural.accuracy);
});
