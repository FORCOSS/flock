"use strict";
const { World, types, randomStream } = require("../src/model.js");
const f = require("../src/features.js");
const random = randomStream(81555);
const integer = (n) => Math.floor(random() * n);
for (let id = 0; id < 5000; id++) {
  const bits = id % 2 === 0 ? 31 : 1 + integer(31);
  const cfg = {
    enabled: types.filter((_, i) => bits & (1 << i)),
    population: 1 + integer(160),
    resources: 1 + integer(60),
    value: 1 + integer(31) / 10,
    cost: 1.5 + integer(46) / 10,
    mix: integer(2) ? "equal" : "random",
    seed: 100000 + id,
  };
  const world = new World(cfg);
  const history = [world.census()],
    pairs = [];
  while (world.day < 20 && world.birds.length) {
    const birds = new Map(world.birds.map((b) => [b.id, b]));
    const { events } = world.step();
    history.push(world.census());
    const contested = events.filter((e) => e.ids.length === 2);
    if (!contested.length) continue;
    const event = contested[integer(contested.length)];
    // Only immutable body size and strategy are used from these birds.
    const [a, b] = event.ids.map((i) => birds.get(i));
    const label = event.kind === "share" ? 2 : Number(event.gains[1] > event.gains[0]);
    pairs.push([f.matchup(a, b), f.payoff(a, b, cfg), label, event.gains[0]]);
  }
  const last = f.shares(history.at(-1)),
    maximum = Math.max(...last);
  const unique = last.filter((x) => x === maximum).length === 1;
  console.log(
    JSON.stringify({
      id,
      pairs,
      mask: f.mask(cfg),
      start: f.leader(cfg, history, 0),
      early: f.leader(cfg, history, 5),
      path: f.trajectory(history),
      winner: world.day === 20 && unique ? last.indexOf(maximum) : null,
    }),
  );
}
