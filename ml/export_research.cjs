"use strict";

// Generates cached synthetic research datasets directly from Flock's JS engine
// so every notebook and benchmark analyzes the exact same simulation as the browser.
const { mkdirSync, writeFileSync } = require("node:fs");
const { resolve } = require("node:path");

const Flock = require("../src/model.js");
const Features = require("../src/features.js");
const Dominance = require("../src/dominance.js");
const Inference = require("../src/inference.js");
const Trained = require("../src/trained.js");
const LongModel = require("../src/long-model.js");

const { World, types, actions, randomStream } = Flock;
const OUT_DIR = resolve(__dirname, ".cache", "research");
mkdirSync(OUT_DIR, { recursive: true });

function runEncountersAndEda() {
  const rng = randomStream(41001);
  const randint = (n) => Math.floor(rng() * n);
  const encounters = [];
  const dailyRows = [];
  const worldSummaries = [];

  const nWorlds = 160;
  for (let wid = 0; wid < nWorlds; wid++) {
    const bits = wid % 2 === 0 ? 31 : 1 + randint(31);
    const enabled = types.filter((_, i) => bits & (1 << i));
    const cfg = {
      enabled,
      population: 20 + randint(121),
      resources: 15 + randint(56),
      value: Number((1.0 + randint(31) / 10).toFixed(1)),
      cost: Number((1.5 + randint(46) / 10).toFixed(1)),
      mix: wid % 3 === 0 ? "equal" : "random",
      seed: 500000 + wid,
      days: 80,
    };
    const world = new World(cfg);
    const recordDaily = wid < 30 && enabled.length === 5;
    for (let day = 0; day < 25 && world.birds.length; day++) {
      const birdMap = new Map(world.birds.map((b) => [b.id, b]));
      if (recordDaily) {
        const counts = world.census().counts;
        const total = world.birds.length;
        const meanSize = world.birds.reduce((s, b) => s + b.size, 0) / total;
        const meanSpeed = world.birds.reduce((s, b) => s + b.speed, 0) / total;
        const meanEnergy = world.birds.reduce((s, b) => s + b.energy, 0) / total;
        dailyRows.push({
          world_id: wid,
          day,
          total,
          shares: types.map((t) => counts[t] / total),
          mean_size: meanSize,
          mean_speed: meanSpeed,
          mean_energy: meanEnergy,
        });
      }
      const { events } = world.step();
      const contested = events.filter((e) => e.ids.length === 2);
      // Sample up to 6 contested encounters per day per world to keep notebooks snappy.
      const limit = Math.min(contested.length, 6);
      for (let m = 0; m < limit; m++) {
        const idx = contested.length <= 6 ? m : Math.floor((m * contested.length) / limit);
        const ev = contested[idx];
        const a = birdMap.get(ev.ids[0]);
        const b = birdMap.get(ev.ids[1]);
        const [actA, actB] = actions(a, b);
        const label = ev.kind === "share" ? 2 : Number(ev.gains[1] > ev.gains[0]);
        const distA = Math.hypot(a.x - ev.point.x, a.y - ev.point.y);
        const distB = Math.hypot(b.x - ev.point.x, b.y - ev.point.y);
        encounters.push({
          world_id: wid,
          day,
          strategy_a: types.indexOf(a.type),
          strategy_b: types.indexOf(b.type),
          action_a: Number(actA),
          action_b: Number(actB),
          size_a: a.size,
          size_b: b.size,
          speed_a: a.speed,
          speed_b: b.speed,
          energy_a: a.energy,
          energy_b: b.energy,
          dist_a: distA,
          dist_b: distB,
          value: cfg.value,
          cost: cfg.cost,
          n_resources: cfg.resources,
          init_pop: cfg.population,
          kind: ev.kind,
          label,
          payoff_a: ev.gains[0],
          payoff_b: ev.gains[1],
          matchup_vec: Features.matchup(a, b),
          payoff_vec: Features.payoff(a, b, cfg),
        });
      }
    }
    const final = world.census();
    worldSummaries.push({
      world_id: wid,
      n_enabled: enabled.length,
      value: cfg.value,
      cost: cfg.cost,
      init_pop: cfg.population,
      final_pop: final.total,
      final_shares: types.map((t) => (final.total ? final.counts[t] / final.total : 0)),
    });
  }

  writeFileSync(
    resolve(OUT_DIR, "encounters.json"),
    JSON.stringify({ types, encounters, daily: dailyRows, worlds: worldSummaries }),
  );
  return { nWorlds, nEncounters: encounters.length };
}

function runEssSweep() {
  // Compare 2-strategy (Dove vs Hawk) ecological Flock runs against classical replicator ESS = min(1, V/C).
  const grid = [
    [1.0, 4.0],
    [1.2, 3.0],
    [1.5, 3.0],
    [2.0, 3.0],
    [2.4, 3.0],
    [3.0, 3.0],
    [3.5, 2.5],
    [4.0, 2.0],
  ];
  const rows = [];
  for (const mutation of [0.0, 0.02]) {
    for (const [value, cost] of grid) {
      const ratios = [];
      for (let rep = 0; rep < 15; rep++) {
        const world = new World({
          enabled: ["Dove", "Hawk"],
          population: 120,
          resources: 60,
          value,
          cost,
          mutation,
          mix: "equal",
          days: 100,
          seed: 700000 + Math.round(mutation * 1000) * 1000 + Math.round(value * 10) * 100 + rep,
        });
        const hist = [world.census()];
        for (let d = 0; d < 100 && world.birds.length; d++) {
          world.batchDay();
          hist.push(world.census());
        }
        if (hist.length > 100 && hist[100].total > 0) {
          const tail = hist.slice(91, 101);
          const hawkShare = tail.reduce((s, r) => s + r.counts.Hawk / r.total, 0) / tail.length;
          ratios.push(hawkShare);
        }
      }
      rows.push({
        mutation,
        value,
        cost,
        v_over_c: value / cost,
        classical_ess: Math.min(1.0, value / cost),
        observed_mean: ratios.length ? ratios.reduce((a, b) => a + b, 0) / ratios.length : null,
        observed_std:
          ratios.length > 1
            ? Math.sqrt(
                ratios.reduce(
                  (s, v) => s + (v - ratios.reduce((a, b) => a + b, 0) / ratios.length) ** 2,
                  0,
                ) / ratios.length,
              )
            : 0,
        n_survived: ratios.length,
      });
    }
  }
  writeFileSync(resolve(OUT_DIR, "ess_sweep.json"), JSON.stringify({ rows }, null, 2));
  return rows.length;
}

function runDominanceAndTrajectories() {
  // Fresh held-out worlds (disjoint seeds >= 900000) for live long-horizon evaluation + trajectory clustering.
  const rng = randomStream(91919);
  const randint = (n) => Math.floor(rng() * n);
  const domRows = [];
  const subsetsBySize = { 2: [], 3: [], 4: [], 5: [] };
  for (let mask = 1; mask < 32; mask++) {
    const enabled = types.filter((_, i) => mask & (1 << i));
    if (enabled.length >= 2) subsetsBySize[enabled.length].push(enabled);
  }

  let seedCounter = 900000;
  for (const k of [2, 3, 4, 5]) {
    const pool = subsetsBySize[k];
    for (let i = 0; i < 150; i++) {
      const enabled = pool[randint(pool.length)];
      const population = 50 + randint(551);
      const resources = 50 + randint(201);
      const value = Number((1.0 + randint(31) / 10).toFixed(1));
      const cost = Number((1.5 + randint(46) / 10).toFixed(1));
      const days = 80 + randint(121);
      const mutation = Number((randint(11) / 100).toFixed(2));
      const cfg = {
        enabled,
        population,
        resources,
        value,
        cost,
        days,
        mutation,
        mix: i % 4 === 0 ? "equal" : "random",
        seed: seedCounter++,
      };
      const world = new World(cfg);
      const x = Dominance.initial(world);
      const present = x.slice(17, 22).filter((v) => v > 0).length;
      if (present < 2) continue;
      const pred = Dominance.forecast(LongModel, x);
      const hist = [world.census()];
      for (let d = 0; d < days && world.birds.length; d++) {
        world.batchDay();
        hist.push(world.census());
      }
      const outcome = Dominance.result(hist, days);
      if (!outcome) continue;
      domRows.push({
        seed: cfg.seed,
        present,
        days,
        features: x,
        js_scores: pred.scores,
        js_choices: pred.choices,
        js_confident: pred.confident,
        winner: outcome.winner,
        final_shares: outcome.shares,
      });
    }
  }

  // 20-day trajectories for PCA / K-Means++ / DBSCAN analysis.
  const trajRows = [];
  const trng = randomStream(62626);
  const trandint = (n) => Math.floor(trng() * n);
  for (let i = 0; i < 1000; i++) {
    const bits = i % 2 === 0 ? 31 : 1 + trandint(31);
    const enabled = types.filter((_, b) => bits & (1 << b));
    const cfg = {
      enabled,
      population: 10 + trandint(151),
      resources: 10 + trandint(51),
      value: Number((1.0 + trandint(31) / 10).toFixed(1)),
      cost: Number((1.5 + trandint(46) / 10).toFixed(1)),
      mix: trandint(2) ? "equal" : "random",
      seed: 950000 + i,
      days: 80,
    };
    const world = new World(cfg);
    const hist = [world.census()];
    for (let d = 0; d < 20 && world.birds.length; d++) {
      world.batchDay();
      hist.push(world.census());
    }
    const path = Features.trajectory(hist);
    if (!path) continue;
    trajRows.push({
      seed: cfg.seed,
      n_enabled: enabled.length,
      value: cfg.value,
      cost: cfg.cost,
      path,
      js_cluster: Inference.cluster(Trained.path, path),
      final_total: hist[20].total,
      final_shares: Features.shares(hist[20]),
    });
  }

  writeFileSync(resolve(OUT_DIR, "dominance_eval.json"), JSON.stringify({ types, rows: domRows }));
  writeFileSync(resolve(OUT_DIR, "trajectories.json"), JSON.stringify({ types, rows: trajRows }));
  return { nDominance: domRows.length, nTrajectories: trajRows.length };
}

const t0 = Date.now();
const encStats = runEncountersAndEda();
const essCount = runEssSweep();
const domStats = runDominanceAndTrajectories();
const elapsed = ((Date.now() - t0) / 1000).toFixed(2);
console.log(
  JSON.stringify(
    {
      outDir: OUT_DIR,
      elapsedSeconds: Number(elapsed),
      ...encStats,
      essGridPoints: essCount,
      ...domStats,
    },
    null,
    2,
  ),
);
