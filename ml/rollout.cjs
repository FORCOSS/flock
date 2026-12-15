"use strict";
const { World, types, randomStream } = require("../src/model.js");
function continueFrom(world, seed) {
  const copy = Object.create(World.prototype);
  Object.assign(copy, world, { birds: world.birds.map((b) => ({ ...b })), random: randomStream(seed) });
  copy.food = copy.scatter();
  return copy;
}
function outcome(world) {
  const scores = new Float64Array(5);
  while (world.day < world.config.days && world.birds.length) {
    world.batchDay();
    if (world.day > world.config.days - 10) {
      const census = world.census();
      for (let i = 0; i < 5; i++) scores[i] += census.counts[types[i]] / census.total;
    }
  }
  return world.birds.length ? scores.indexOf(Math.max(...scores)) : -1;
}
function run(cfg) {
  const w = new World(cfg);
  const copies = Array.from({ length: cfg.repeats }, (_, i) => continueFrom(w, cfg.seed + i + 1));
  for (let i = 0; i < 5; i++) w.batchDay();
  const late = Array.from({ length: cfg.repeats }, (_, i) => continueFrom(w, cfg.seed + i + 6));
  return [outcome(w), ...copies.map(outcome), ...late.map(outcome)];
}
module.exports = { run, continueFrom, outcome };
