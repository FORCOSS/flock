"use strict";
const { readFileSync, mkdirSync, writeFileSync } = require("node:fs");
const { resolve } = require("node:path");

const path = (name) => resolve(__dirname, "..", name);
const read = (name) => readFileSync(path(name), "utf8");
const html = read("index.html")
  .replace(
    /<link rel="stylesheet" href="([^"]+)"\s*\/?>/g,
    (_, file) => `<style>\n${read(file)}</style>`,
  )
  .replace(/<script(?:\s+defer)?\s+src="([^"]+)"><\/script>/g, (_, file) => `<script>\n${read(file)}</script>`);
if (html.includes('src="src/') || html.includes('href="src/')) throw new Error("Unbundled resource");
mkdirSync(path("dist"), { recursive: true });
writeFileSync(path("dist/flock.html"), html.replace("</head>", `<!--\n${read("LICENSE")}-->\n</head>`));
