"use strict";

// A classic script keeps the same model usable from file:// and from Node.
const Flock = (() => {
  const types = Object.freeze(["Dove", "Hawk", "Bourgeois", "Retaliator", "Assessor"]);
  const defaults = Object.freeze({
    population: 50,
    resources: 20,
    value: 2,
    cost: 3,
    seed: 42,
    enabled: types,
    mix: "equal",
    mutation: 0.02,
    capacity: 2000,
    days: 100,
    threshold: 2,
    sizeNoise: 0.1,
    speedNoise: 0.1,
    sizeCost: 0.15,
    speedCost: 0.15,
  });

  function settings(options) {
    const cfg = { ...defaults, ...options };
    for (const [key, limit] of Object.entries({
      population: 2000,
      capacity: 2000,
      resources: 300,
      seed: 0xffffffff,
    })) {
      const n = cfg[key];
      if (!Number.isInteger(n) || n < (key === "seed" ? 0 : 1) || n > limit) throw new RangeError(key);
    }
    for (const key of ["value", "cost", "mutation"]) {
      if (!Number.isFinite(cfg[key]) || cfg[key] < 0 || (key !== "mutation" && !cfg[key]))
        throw new RangeError(key);
    }
    if (cfg.population > cfg.capacity || cfg.mutation > 1 || !["equal", "random"].includes(cfg.mix))
      throw new RangeError("Invalid population, mutation rate or mix");
    if (!Number.isInteger(cfg.days) || cfg.days < 80 || cfg.days > 200) throw new RangeError("days");
    for (const [key, min, max] of [
      ["threshold", 2, 3],
      ["sizeNoise", 0.05, 0.2],
      ["speedNoise", 0.05, 0.2],
      ["sizeCost", 0.05, 0.3],
      ["speedCost", 0.05, 0.3],
    ]) {
      if (!Number.isFinite(cfg[key]) || cfg[key] < min || cfg[key] > max) throw new RangeError(key);
    }
    const enabled = types.filter((t) => cfg.enabled?.includes(t));
    if (!Array.isArray(cfg.enabled) || !enabled.length || enabled.length !== cfg.enabled.length)
      throw new RangeError("Choose distinct known strategies");
    if (cfg.counts) {
      if (
        !Array.isArray(cfg.counts) ||
        cfg.counts.length !== enabled.length ||
        cfg.counts.some((n) => !Number.isInteger(n) || n < 0) ||
        cfg.counts.reduce((a, b) => a + b) !== cfg.population
      )
        throw new RangeError("counts");
      cfg.counts = Object.freeze(enabled.map((t) => cfg.counts[cfg.enabled.indexOf(t)]));
    }
    return Object.freeze({ ...cfg, enabled: Object.freeze(enabled) });
  }

  // Counter-based sequence with a 32-bit integer avalanche. Each world owns its stream.
  function randomStream(seed) {
    let n = seed;
    return () => {
      n = (n + 0x9e3779b9) >>> 0;
      let x = Math.imul(n ^ (n >>> 16), 0x85ebca6b);
      x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35);
      return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
    };
  }

  function aggressive(self, other, first) {
    switch (self.type) {
      case "Hawk":
        return true;
      case "Bourgeois":
        return first;
      case "Assessor":
        return self.size >= other.size;
      case "Dove":
      case "Retaliator":
        return false;
      default:
        throw new Error("Unknown strategy");
    }
  }

  // a arrived first. Only two aggressive actions consume a random draw.
  function actions(a, b) {
    const first = aggressive(a, b, true);
    const second = aggressive(b, a, false);
    const x = first || (a.type === "Retaliator" && second);
    const y = second || (b.type === "Retaliator" && first);
    return [x, y];
  }

  function encounter(a, b, { value, cost }, random) {
    const [x, y] = actions(a, b);
    if (!x && !y) return { kind: "share", gains: [value / 2, value / 2] };
    if (x !== y) return { kind: "yield", gains: x ? [value, 0] : [0, value] };
    const win = random() < a.size / (a.size + b.size);
    return { kind: "fight", gains: win ? [value, -cost] : [-cost, value] };
  }

  function allocate({ enabled, population, mix, counts: fixed }, random) {
    if (fixed) return enabled.flatMap((type, i) => Array(fixed[i]).fill(type));
    // Normalized independent exponentials give Dirichlet(1,...,1).
    const weights = enabled.map(() => (mix === "equal" ? 1 : -Math.log(1 - random())));
    const sum = weights.reduce((s, x) => s + x, 0);
    const quotas = weights.map((w) => population * (sum ? w / sum : 1 / weights.length));
    const counts = quotas.map(Math.floor);
    const order = quotas
      .map((q, i) => ({ i, fraction: q - counts[i] }))
      .sort((a, b) => b.fraction - a.fraction);
    const left = population - counts.reduce((s, n) => s + n, 0);
    for (const { i } of order.slice(0, left)) counts[i]++;
    return enabled.flatMap((type, i) => Array(counts[i]).fill(type));
  }

  function route(bird, food) {
    let best = Infinity,
      target;
    for (const point of food) {
      const d = (bird.x - point.x) ** 2 + (bird.y - point.y) ** 2;
      if (d < best) {
        best = d;
        target = point;
      }
    }
    return { bird, target, time: Math.sqrt(best) / bird.speed };
  }

  class World {
    constructor(options = {}) {
      this.config = settings(options);
      this.random = randomStream(this.config.seed);
      this.nextId = 0;
      this.day = 0;
      this.birds = allocate(this.config, this.random).map((type) => this.spawn(type));
      this.food = this.scatter();
    }

    normal(center, spread, low, high) {
      const radius = Math.sqrt(-2 * Math.log(1 - this.random()));
      const z = radius * Math.cos(2 * Math.PI * this.random());
      return Math.max(low, Math.min(high, center + spread * z));
    }

    spawn(type, parent) {
      const { enabled, mutation } = this.config;
      if (parent && enabled.length > 1 && this.random() < mutation) {
        const choices = enabled.filter((t) => t !== type);
        type = choices[Math.floor(this.random() * choices.length)];
      }
      const trait = (key) =>
        this.normal(parent?.[key] ?? 1, parent ? this.config[key + "Noise"] : 0.15, 0.5, 2);
      const location = (key) => (parent ? this.normal(parent[key], 0.02, 0, 1) : this.random());
      return {
        type,
        id: this.nextId++,
        energy: 1,
        size: trait("size"),
        speed: trait("speed"),
        x: location("x"),
        y: location("y"),
      };
    }

    scatter() {
      return Array.from({ length: this.config.resources }, () => ({
        x: this.random(),
        y: this.random(),
      }));
    }

    census() {
      const counts = Object.fromEntries(types.map((t) => [t, 0]));
      for (const bird of this.birds) counts[bird.type]++;
      return { day: this.day, total: this.birds.length, counts };
    }

    // Reading routes leaves the stream untouched, even during animation or pause.
    routes() {
      return this.birds.map((b) => route(b, this.food));
    }

    // Headless runs only need the first two arrivals, in resource order.
    batchDay() {
      const n = this.food.length;
      const best = new Float64Array(n).fill(Infinity),
        next = best.slice();
      const left = new Array(n),
        right = new Array(n);
      for (const bird of this.birds) {
        let distance = Infinity,
          id = -1;
        for (let i = 0; i < n; i++) {
          const dx = bird.x - this.food[i].x,
            dy = bird.y - this.food[i].y,
            d = dx * dx + dy * dy;
          if (d < distance) {
            distance = d;
            id = i;
          }
        }
        const t = Math.sqrt(distance) / bird.speed;
        if (t < best[id]) {
          next[id] = best[id];
          right[id] = left[id];
          best[id] = t;
          left[id] = bird;
        } else if (t < next[id]) {
          next[id] = t;
          right[id] = bird;
        }
      }
      for (let i = 0; i < n; i++) {
        const a = left[i],
          b = right[i];
        if (!a) continue;
        if (!b) {
          a.energy += this.config.value;
          continue;
        }
        const { gains } = encounter(a, b, this.config, this.random);
        a.energy += gains[0];
        b.energy += gains[1];
      }
      this.finishDay();
    }

    step() {
      if (!this.birds.length) return null;
      const groups = new Map(this.food.map((point) => [point, []]));
      for (const trip of this.routes()) groups.get(trip.target).push(trip);
      const events = [];
      for (const [point, trips] of groups) {
        if (!trips.length) continue;
        trips.sort((a, b) => a.time - b.time);
        const pair = trips.slice(0, 2).map((t) => t.bird);
        const result =
          pair.length === 1
            ? { kind: "solo", gains: [this.config.value] }
            : encounter(...pair, this.config, this.random);
        pair.forEach((bird, i) => {
          bird.energy += result.gains[i];
        });
        events.push({ point, ids: pair.map((b) => b.id), ...result });
      }
      return { events, ...this.finishDay() };
    }

    finishDay() {
      const before = this.birds.length;
      for (const bird of this.birds) {
        bird.energy -=
          0.5 * (1 + this.config.sizeCost * (bird.size - 1) + this.config.speedCost * (bird.speed - 1));
      }
      const parents = this.birds.filter((b) => b.energy > 0);
      const children = this.breed(parents);
      this.birds = parents.concat(children);
      this.day++;
      this.food = this.birds.length ? this.scatter() : [];
      return { births: children.length, deaths: before - parents.length };
    }

    breed(parents) {
      const quota = (b) =>
        b.energy >= this.config.threshold + 1 ? 2 : b.energy >= this.config.threshold ? 1 : 0;
      let spaces = this.config.capacity - parents.length;
      const demand = parents.reduce((n, bird) => n + quota(bird), 0);
      if (spaces && demand > spaces) {
        // Lottery for scarce slots avoids privileging the first strategy.
        for (let i = parents.length - 1; i > 0; i--) {
          const j = Math.floor(this.random() * (i + 1));
          [parents[i], parents[j]] = [parents[j], parents[i]];
        }
      }
      const children = [];
      for (const parent of parents) {
        const n = Math.min(spaces, quota(parent));
        for (let i = 0; i < n; i++) children.push(this.spawn(parent.type, parent));
        parent.energy -= n;
        spaces -= n;
      }
      return children;
    }
  }

  const evolutionKeys = ["mutation", "threshold", "sizeNoise", "speedNoise", "sizeCost", "speedCost"];
  const uiRanges = { value: [1, 4], cost: [1.5, 6], mutation: [0, 0.1] };
  const queryFields = [
    [["pop", "population"], "population", 1, 2000, true, false],
    [["res", "resources"], "resources", 1, 300, true, false],
    [["seed"], "seed", 0, 0xffffffff, true, false],
    [["days"], "days", 80, 200, true, false],
    [["v", "value"], "value", 0, Infinity, false, true],
    [["c", "cost"], "cost", 0, Infinity, false, true],
    [["mut", "mutation"], "mutation", 0, 1, false, false],
    [["thr", "threshold"], "threshold", 2, 3, false, false],
    [["sn", "sizeNoise"], "sizeNoise", 0.05, 0.2, false, false],
    [["spn", "speedNoise"], "speedNoise", 0.05, 0.2, false, false],
    [["sc", "sizeCost"], "sizeCost", 0.05, 0.3, false, false],
    [["spc", "speedCost"], "speedCost", 0.05, 0.3, false, false],
  ];

  function configToQuery(cfg) {
    const c = settings(cfg);
    const params = new URLSearchParams();
    params.set("pop", String(c.population));
    params.set("res", String(c.resources));
    params.set("v", String(c.value));
    params.set("c", String(c.cost));
    params.set("seed", String(c.seed));
    params.set("days", String(c.days));
    params.set("mix", c.mix);
    params.set("enabled", c.enabled.join(","));
    for (const key of evolutionKeys) {
      if (c[key] !== defaults[key]) params.set(key, String(c[key]));
    }
    return params.toString();
  }

  function configFromQuery(search, base = defaults, { clampToUi = false } = {}) {
    const fallback = settings(base);
    if (typeof search !== "string") return fallback;
    const raw = search.startsWith("?") ? search.slice(1) : search;
    if (!raw) return fallback;
    const params = new URLSearchParams(raw);
    const next = { ...fallback };
    for (const [names, key, min, max, integer, strictMin] of queryFields) {
      const name = names.find((k) => params.has(k));
      if (!name) continue;
      const text = params.get(name).trim();
      if (!text) continue;
      const n = Number(text);
      if (!Number.isFinite(n) || (integer && !Number.isInteger(n))) continue;
      const [lo, hi] = clampToUi && uiRanges[key] ? uiRanges[key] : [min, max];
      const aboveMin = strictMin && !(clampToUi && uiRanges[key]) ? n > lo : n >= lo;
      if (aboveMin && n <= hi) next[key] = n;
    }
    if (params.has("mix")) {
      const mix = params.get("mix").trim();
      if (mix === "equal" || mix === "random") next.mix = mix;
    }
    if (params.has("enabled")) {
      const list = params
        .get("enabled")
        .split(/[,|]/)
        .map((s) => s.trim())
        .filter(Boolean);
      if (list.length && list.every((t) => types.includes(t))) {
        next.enabled = types.filter((t) => list.includes(t));
      }
    }
    try {
      return settings(next);
    } catch {
      return fallback;
    }
  }

  return {
    World,
    actions,
    encounter,
    defaults,
    types,
    randomStream,
    configToQuery,
    configFromQuery,
  };
})();
if (typeof module !== "undefined") module.exports = Flock;
