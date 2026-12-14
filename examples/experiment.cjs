"use strict";
const { World, types } = require("../src/model.js");

console.log(["cost", "day", "total", ...types].join(","));
for (const cost of [1.5, 6]) {
  const world = new World({ population: 10, resources: 4, value: 3, seed: 5, cost });
  do {
    const { day, total, counts } = world.census();
    console.log([cost, day, total, ...types.map((t) => counts[t])].join(","));
  } while (world.day < 20 && world.step());
}
