"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { World, encounter, defaults, types, configToQuery, configFromQuery } = require("../src/model.js");
const agent = (type, size = 1) => ({ type, size });

test("all 25 ordered matchups at equal size, with the owner first", () => {
  // S = share, F = fight, A/B = uncontested winner.
  const table = ["SBSSB", "AFAFF", "AFAFF", "SFSSF", "AFAFF"];
  types.forEach((a, i) =>
    types.forEach((b, j) => {
      const { gains, kind } = encounter(agent(a), agent(b), defaults, () => 0);
      const expected = table[i][j];
      assert.deepEqual(gains, { S: [1, 1], F: [2, -3], A: [2, 0], B: [0, 2] }[expected], a + "/" + b);
      assert.equal(kind, { S: "share", F: "fight", A: "yield", B: "yield" }[expected]);
    }),
  );
});

test("assessors defer to larger opponents, fighting odds are proportional to size", () => {
  const b = agent("Hawk", 1.5);
  assert.deepEqual(encounter(agent("Assessor", 0.5), b, defaults).gains, [0, 2]);
  const fight = (r) => encounter(agent("Hawk", 0.5), b, defaults, () => r).gains;
  assert.deepEqual(fight(0.24999), [2, -3]);
  assert.deepEqual(fight(0.25), [-3, 2]);
});

test("nearest resource, earliest two by travel time, no reward for third", () => {
  const w = new World({ population: 3, resources: 2, enabled: ["Dove"] });
  w.food = [
    { x: 0, y: 0 },
    { x: 1, y: 1 },
  ];
  w.birds.forEach((b, i) =>
    Object.assign(b, { x: [0.2, 0.3, 0.1][i], y: 0, speed: [0.5, 2, 1][i], size: 1 }),
  );
  const { events } = w.step();
  assert.equal(events.length, 1);
  assert.deepEqual(events[0].ids, [2, 1]);
  assert.deepEqual(
    w.birds.map((b) => b.energy),
    [0.5375, 1.425, 1.5],
  );
});

test("energy carries across days, parents pay per child, census includes births", () => {
  const w = new World({ population: 1, resources: 1, value: 1.5 });
  Object.assign(w.birds[0], { speed: 1, size: 1, energy: 2.5 });
  assert.equal(w.step().births, 2);
  assert.equal(w.census().total, 3);
  assert.deepEqual(
    w.birds.map((b) => b.energy),
    [1.5, 1, 1],
  );
  w.step();
  assert.ok(w.birds[0].energy >= 1);
});

test("two hawks, one patch, one death, one birth", () => {
  const w = new World({ population: 2, resources: 1, enabled: ["Hawk"] });
  const result = w.step();
  assert.deepEqual(result.events[0].gains.slice().sort(), [-3, 2]);
  assert.equal(result.births, 1);
  assert.equal(result.deaths, 1);
});

test("extinction at exactly zero is terminal", () => {
  const w = new World({ population: 1, resources: 1, value: 0.25 });
  Object.assign(w.birds[0], { energy: 0.25, size: 1, speed: 1 });
  w.step();
  assert.equal(w.census().total, 0);
  assert.equal(w.step(), null);
  assert.equal(w.day, 1);
});

test("all 31 nonempty sets remain closed under forced mutation and capacity pressure", () => {
  for (let mask = 1; mask < 32; mask++) {
    const enabled = types.filter((_, i) => mask & (1 << i));
    const w = new World({ enabled, mutation: 1, population: 9, capacity: 11, mix: "random", value: 4 });
    assert.equal(w.birds.length, 9);
    for (let day = 0; day < 8; day++) {
      w.step();
      assert.ok(w.birds.length <= 11);
      for (const b of w.birds) {
        assert.ok(enabled.includes(b.type) && b.energy > 0);
        assert.ok(b.size >= 0.5 && b.size <= 2 && b.speed >= 0.5 && b.speed <= 2);
        assert.ok(b.x >= 0 && b.x <= 1 && b.y >= 0 && b.y <= 1);
      }
    }
  }
});

test("seeded replay is unaffected by reading routes and census", () => {
  const a = new World(),
    b = new World();
  for (let day = 0; day < 20; day++) {
    a.routes();
    a.census();
    assert.deepEqual(a.step(), b.step());
    assert.deepEqual(a.birds, b.birds);
  }
  assert.deepEqual(Object.values(a.census().counts), [9, 10, 14, 15, 13]);
  assert.notDeepEqual(a.food, new World({ seed: 1 }).food);
});

test("invalid inputs rejected", () => {
  for (const cfg of [
    { population: 0 },
    { resources: 1.2 },
    { cost: Infinity },
    { value: 0 },
    { seed: -1 },
    { seed: 2 ** 32 },
    { mutation: 1.1 },
    { enabled: [] },
    { enabled: ["Hawk", "Hawk"] },
    { enabled: ["unknown"] },
    { capacity: 2 },
  ])
    assert.throws(() => new World(cfg), RangeError);
});

test("URL config serialization round-trips and validates safely", () => {
  const base = { ...defaults, resources: 50, value: 1.2 };
  const custom = {
    ...defaults,
    population: 40,
    resources: 20,
    value: 2,
    cost: 6,
    seed: 5,
    days: 150,
    mix: "random",
    enabled: ["Dove", "Hawk", "Assessor"],
    sizeNoise: 0.18,
    sizeCost: 0.08,
    mutation: 0.08,
  };
  const query = configToQuery(custom);
  assert.match(query, /pop=40/);
  assert.match(query, /sizeNoise=0\.18/);
  assert.doesNotMatch(query, /threshold=/);
  const parsed = configFromQuery("?" + query, base, { clampToUi: true });
  assert.equal(parsed.population, 40);
  assert.equal(parsed.resources, 20);
  assert.equal(parsed.cost, 6);
  assert.equal(parsed.days, 150);
  assert.equal(parsed.mix, "random");
  assert.deepEqual(parsed.enabled, ["Dove", "Hawk", "Assessor"]);
  assert.equal(parsed.sizeNoise, 0.18);
  assert.equal(parsed.sizeCost, 0.08);
  assert.equal(parsed.mutation, 0.08);

  // Invalid parameters fall back safely to base without throwing.
  const recovered = configFromQuery(
    "?pop=bad&res=999&v=0.2&c=99&seed=-5&days=30&mix=chaos&enabled=Dove,Ghost&mutation=0.9",
    base,
    { clampToUi: true },
  );
  assert.equal(recovered.population, base.population);
  assert.equal(recovered.resources, base.resources);
  assert.equal(recovered.value, base.value);
  assert.equal(recovered.cost, base.cost);
  assert.equal(recovered.seed, base.seed);
  assert.equal(recovered.days, base.days);
  assert.equal(recovered.mix, base.mix);
  assert.deepEqual(recovered.enabled, base.enabled);
  assert.equal(recovered.mutation, base.mutation);

  // Partial valid + invalid preserves valid parameters and deduplicates/sorts strategies.
  const partial = configFromQuery("?pop=120&v=bad&enabled=Assessor,Dove,Assessor", base);
  assert.equal(partial.population, 120);
  assert.equal(partial.value, base.value);
  assert.deepEqual(partial.enabled, ["Dove", "Assessor"]);
});
