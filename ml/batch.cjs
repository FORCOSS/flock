"use strict";
const { Worker, isMainThread, parentPort } = require("node:worker_threads");
const fs = require("node:fs");
const { resolve } = require("node:path");
const { availableParallelism } = require("node:os");
const { run } = require("./rollout.cjs");

if (!isMainThread) {
  parentPort.on("message", (chunk) => parentPort.postMessage(chunk.map((c) => [c.seed, ...run(c)])));
} else {
  const split = process.argv[2];
  if (!["train", "validation", "test"].includes(split)) throw Error("Choose train, validation or test");
  const input = resolve(__dirname, ".cache", split + ".jsonl");
  const tasks = fs
    .readFileSync(input, "utf8")
    .trim()
    .split("\n")
    .map((line) => JSON.parse(line));
  const result = new Map();
  const start = Date.now();
  function dispatch(worker) {
    if (tasks.length) worker.postMessage(tasks.splice(0, 10));
    else worker.terminate();
  }
  const jobs = Math.min(8, availableParallelism(), Number(process.env.FLOCK_WORKERS || 8));
  if (!Number.isInteger(jobs) || jobs < 1) throw Error("FLOCK_WORKERS must be a positive integer");
  for (let i = 0; i < jobs; i++) {
    const worker = new Worker(__filename);
    worker.on("message", (rows) => {
      for (const [id, ...labels] of rows) result.set(id, labels);
      if (result.size % 500 === 0)
        console.log(split, result.size, Math.round((Date.now() - start) / 1000) + "s");
      dispatch(worker);
    });
    dispatch(worker);
  }
  process.once("beforeExit", () => {
    if (result.size !== fs.readFileSync(input, "utf8").trim().split("\n").length)
      throw Error("Missing worlds");
    fs.writeFileSync(input + ".labels", JSON.stringify(Object.fromEntries(result)));
  });
}
