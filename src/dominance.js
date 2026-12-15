"use strict";

// Initial observations for the long-horizon model. Never look at food or advance the RNG.
const Dominance = ((engine) => {
  const { types, actions } = engine;
  function sample(group, limit) {
    if (group.length <= limit) return group;
    const stride = (group.length - 1) / (limit - 1);
    return Array.from(
      { length: limit },
      (_, i) => group[i === limit - 1 ? group.length - 1 : Math.floor(i * stride)],
    );
  }
  function moments(group, key) {
    if (!group.length) return [0, 0];
    const mean = group.reduce((s, b) => s + b[key], 0) / group.length;
    return [mean, Math.sqrt(group.reduce((s, b) => s + (b[key] - mean) ** 2, 0) / group.length)];
  }
  function vicinity(group, birds) {
    const freq = Array(5).fill(0);
    if (!group.length || birds.length === 1) return [0, freq];
    const queries = sample(group, 64),
      k = Math.min(4, birds.length - 1);
    let distance = 0;
    for (const a of queries) {
      const neighbors = new Array(k),
        distances = Array(k).fill(Infinity);
      for (const b of birds) {
        if (b === a) continue;
        const d = (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
        if (d >= distances[k - 1]) continue;
        let j = k - 1;
        while (j > 0 && d < distances[j - 1]) {
          distances[j] = distances[j - 1];
          neighbors[j] = neighbors[j - 1];
          j--;
        }
        distances[j] = d;
        neighbors[j] = b;
      }
      distance += Math.sqrt(distances[0]);
      for (const b of neighbors) freq[types.indexOf(b.type)]++;
    }
    return [
      (distance * Math.sqrt(birds.length)) / queries.length,
      freq.map((v) => v / (queries.length * k)),
    ];
  }
  function expected(a, b, cfg) {
    const first = actions(a, b),
      second = actions(b, a);
    const fight = (a.size * cfg.value - b.size * cfg.cost) / (a.size + b.size);
    const reward = (x, y) => (x ? (y ? fight : cfg.value) : y ? 0 : cfg.value / 2);
    return (a.speed * reward(...first) + b.speed * reward(second[1], second[0])) / (a.speed + b.speed);
  }
  function initial(world) {
    if (world.day !== 0) throw Error("Starting observations must be collected on day zero");
    const { config: c, birds } = world,
      n = birds.length;
    const groups = types.map((t) => birds.filter((b) => b.type === t));
    const params = [
      c.value,
      c.cost,
      c.mutation,
      n,
      c.resources,
      c.threshold,
      c.days,
      c.sizeNoise,
      c.speedNoise,
      c.sizeCost,
      c.speedCost,
    ];
    const flags = types.map((t) => Number(c.enabled.includes(t)));
    const shares = groups.map((group) => group.length / n);
    const derived = [
      c.value / c.cost,
      c.resources / n,
      (2 * c.value * c.resources) / n,
      0.5 + c.value - c.threshold,
      c.cost / 1.5,
      c.days * c.mutation,
      n,
    ];
    const samples = groups.map((g) => sample(g, 16));
    const stats = [],
      local = [];
    for (const [i, group] of groups.entries()) {
      const [distance, neighbors] = vicinity(group, birds);
      stats.push(...moments(group, "size"), ...moments(group, "speed"), distance, neighbors[i]);
      let weighted = 0;
      for (let j = 0; j < 5; j++) {
        if (!neighbors[j]) continue;
        let total = 0;
        for (const a of samples[i]) for (const b of samples[j]) total += expected(a, b, c);
        weighted += (neighbors[j] * total) / (samples[i].length * samples[j].length);
      }
      local.push(weighted);
    }
    return [...params, ...flags, c.enabled.length, ...shares, ...derived, ...stats, ...local];
  }

  function result(history, days) {
    if (!history[days]?.total) return null;
    const window = history.slice(days - 9, days + 1);
    const shares = types.map((t) => window.reduce((s, r) => s + r.counts[t] / r.total, 0) / 10);
    return { shares, winner: shares.indexOf(Math.max(...shares)) };
  }
  function bin(cuts, x) {
    let lo = 0,
      hi = cuts.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (x < cuts[mid]) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  }
  function softmax(values) {
    const max = Math.max(...values);
    const exp = values.map((v) => Math.exp(v - max));
    const total = exp.reduce((a, b) => a + b);
    return exp.map((v) => v / total);
  }
  function scoresFor(model, x) {
    const z = x.map((v, i) => (v - model.mean[i]) / model.scale[i]);
    let hidden = z;
    for (const [weights, bias] of model.layers) {
      const outputs = weights.map((w, i) => w.reduce((s, v, j) => s + v * hidden[j], 0) + bias[i]);
      hidden = weights.length === 5 ? softmax(outputs) : outputs.map((v) => Math.max(0, v));
    }
    const indices = z.map((v, i) => bin(model.edges[i], v));
    const logits = model.prior.slice();
    model.trees.forEach(([nodes, leaves], k) => {
      let position = 0;
      while (position < nodes.length) {
        const [feature, cut] = nodes[position];
        position = position * 2 + 1 + Number(feature >= 0 && indices[feature] > cut);
      }
      logits[k % 5] += leaves[position - nodes.length];
    });
    const combined = softmax(logits).map((v, i) => (v + hidden[i]) * x[11 + i]);
    const total = combined.reduce((a, b) => a + b);
    return combined.map((v) => v / total);
  }
  function forecast(model, x) {
    const scores = scoresFor(model, x);
    const first = scores.indexOf(Math.max(...scores));
    const choices = [first];
    const present = x.slice(17, 22).filter((v) => v > 0).length;
    if (present > 1) {
      let best = -1,
        margin = -Infinity;
      for (let j = 0; j < 5; j++) {
        const excess = scores[j] - model.cuts[j];
        if (j !== first && scores[j] > 0 && excess >= 0 && excess > margin) {
          margin = excess;
          best = j;
        }
      }
      if (best !== -1) choices.push(best);
    }
    return { scores, choices, present, confident: scores[first] >= model.confidence };
  }
  return { initial, result, forecast };
})(typeof module === "undefined" ? Flock : require("./model.js"));
if (typeof module !== "undefined") module.exports = Dominance;
