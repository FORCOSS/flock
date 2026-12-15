"use strict";

// Shared between the synthetic training runs and offline inference.
const Features = ((engine) => {
  const { types } = engine;
  const shares = (row) => types.map((type) => row.counts[type] / Math.max(1, row.total));
  const mask = (cfg) => types.map((t) => Number(cfg.enabled.includes(t)));
  function leader(cfg, history, day) {
    if (![0, 5].includes(day) || !history[day]) return null;
    const inputs = [
      ...mask(cfg),
      ...shares(history[0]),
      Math.log(cfg.population),
      Math.log(cfg.resources),
      cfg.value,
      cfg.cost,
      Math.log(cfg.population / cfg.resources),
    ];
    if (day === 5) inputs.push(...shares(history[5]), Math.log1p(history[5].total));
    return inputs;
  }
  function trajectory(history) {
    if (!history[20]) return null;
    return [0, 5, 10, 15, 20].flatMap((day) => {
      const row = history[day];
      const fractions = shares(row);
      return [
        Math.max(...fractions),
        fractions.reduce((sum, x) => sum + x * x, 0),
        Math.log((1 + row.total) / (1 + history[0].total)),
      ];
    });
  }
  // The outcome classifier sees only information available before the decision.
  function matchup(a, b) {
    return [
      types.indexOf(a.type),
      types.indexOf(b.type),
      Number(a.size >= b.size),
      a.size / (a.size + b.size),
    ];
  }
  function payoff(a, b, cfg) {
    const [x, y] = engine.actions(a, b);
    const odds = a.size / (a.size + b.size);
    return [
      !x && !y ? cfg.value : 0,
      x && !y ? cfg.value : 0,
      x && y ? cfg.value * odds : 0,
      x && y ? cfg.cost * (1 - odds) : 0,
    ];
  }
  return { shares, mask, leader, trajectory, matchup, payoff };
})(typeof module === "undefined" ? Flock : require("./model.js"));
if (typeof module !== "undefined") module.exports = Features;
