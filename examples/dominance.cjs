"use strict";
const { World, types } = require("../src/model.js");
const model = require("../src/long-model.js");
const { initial, forecast, result } = require("../src/dominance.js");

const world = new World({ population: 50, resources: 50, value: 1.2, cost: 3, days: 100, seed: 42 });
const { scores, choices } = forecast(model, initial(world));
console.log("Initial shortlist", choices.map((i) => types[i]).join(" or "));
const history = [world.census()];
while (world.day < world.config.days && world.step()) history.push(world.census());
const actual = result(history, world.config.days);
if (!actual) throw new Error("No population at the selected horizon");
console.table(
  types.map((strategy, i) => ({
    strategy,
    winProbability: scores[i].toFixed(4),
    countAtDay20: history[20].counts[strategy],
    meanShareDays91To100: actual.shares[i].toFixed(4),
  })),
);
console.log("Dominant strategy", types[actual.winner]);
