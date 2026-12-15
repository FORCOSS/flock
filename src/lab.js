"use strict";

const Lab = ((engine, features, ml, models) => {
  const { types } = engine;
  function projection(config, history, key, day) {
    const vector = features.leader(config, history, day);
    return vector ? ml.forecast(models[key], vector) : null;
  }
  function nextPair(config, trips) {
    const groups = new Map();
    for (const { bird, target, time } of trips) {
      if (!groups.has(target)) groups.set(target, []);
      groups.get(target).push({ bird, time });
    }
    const group = [...groups.values()].find((g) => g.length >= 2);
    if (!group) return null;
    const [a, b] = group.sort((x, y) => x.time - y.time).map((t) => t.bird);
    const scores = ml.walk(models.outcome, features.matchup(a, b));
    const gain = ml.dot(models.payoff, features.payoff(a, b, config));
    return { a, b, scores, gain };
  }
  function analyze(config, history, trips) {
    const path = features.trajectory(history);
    const id = path ? ml.cluster(models.path, path) : null;
    const profile = id === null ? null : models.path.profiles[id];
    const actual = history[20];
    const leaders = actual?.total
      ? types.filter((t) => actual.counts[t] === Math.max(...Object.values(actual.counts)))
      : [];
    return {
      start: projection(config, history, "start", 0),
      early: projection(config, history, "early", 5),
      actual,
      leaders,
      profile,
      pair: nextPair(config, trips),
      outside: config.population > 160 || config.resources > 60,
    };
  }
  return { analyze, nextPair };
})(
  ...(typeof module === "undefined"
    ? [Flock, Features, Inference, Trained]
    : [
        require("./model.js"),
        require("./features.js"),
        require("./inference.js"),
        require("./trained.js"),
      ]),
);
if (typeof module !== "undefined") module.exports = Lab;
