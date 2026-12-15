"use strict";
const { readFileSync, createWriteStream } = require("node:fs");
const path = require("node:path");
const { World } = require("../src/model.js");
const { initial } = require("../src/dominance.js");
const { once } = require("node:events");
async function extract(split) {
  if (!["train", "validation", "test"].includes(split)) throw Error("Unknown split");
  const file = path.resolve(__dirname, ".cache", split + ".jsonl");
  const stream = createWriteStream(file + ".features");
  for (const line of readFileSync(file, "utf8").trim().split("\n")) {
    const cfg = JSON.parse(line);
    const x = initial(new World(cfg));
    if (x.length !== 64 || !x.every(Number.isFinite)) throw Error("Invalid initial features");
    if (!stream.write(JSON.stringify([cfg.seed, ...x]) + "\n")) await once(stream, "drain");
  }
  stream.end();
}
extract(process.argv[2]).catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
