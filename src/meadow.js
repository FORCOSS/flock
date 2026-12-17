"use strict";

// Orthographic island. Coordinates and camera transforms never feed back into the model.
const Meadow = (() => {
  const plumage = {
    Dove: ["#a5eaff", "#52aafc", "#285daf"],
    Hawk: ["#ffb17e", "#ff6244", "#ab312b"],
    Bourgeois: ["#ffef7b", "#ffbf25", "#de7712"],
    Retaliator: ["#e3baff", "#af79fc", "#7540ba"],
    Assessor: ["#92ffce", "#22d6a5", "#078c74"],
  };
  const tau = Math.PI * 2;
  function paint(c) {
    function ellipse(x, y, rx, ry, color, angle = 0) {
      c.beginPath();
      c.ellipse(x, y, rx, ry, angle, 0, tau);
      c.fillStyle = color;
      c.fill();
    }
    function polygon(points, color, lineWidth = 0) {
      c.beginPath();
      for (const [x, y] of points) c.lineTo(x, y);
      c.closePath();
      if (lineWidth) {
        c.lineWidth = lineWidth;
        c.strokeStyle = color;
        c.stroke();
      } else {
        c.fillStyle = color;
        c.fill();
      }
    }
    return { ellipse, polygon };
  }
  function bird(type) {
    const canvas = document.createElement("canvas");
    canvas.width = 128;
    canvas.height = 120;
    const c = canvas.getContext("2d");
    const { ellipse: e, polygon: p } = paint(c);
    const [light, mid, shadow] = plumage[type];
    function sphere(x, y, r, colors) {
      const g = c.createRadialGradient(x, y, 0, x, y, r);
      colors.forEach((v, i) => g.addColorStop(i / (colors.length - 1), v));
      return g;
    }
    for (const x of [49, 77]) e(x, 109, 12, 5, "#db741a");
    e(23, 73, 22, 9, shadow, 0.5);
    e(22, 65, 21, 9, mid, 0.71);
    e(62, 72, 45, 38, sphere(46, 45, 68, [light, mid, shadow]));
    e(76, 80, 30, 27, sphere(67, 66, 47, ["#fffff8", "#fff6d8", "#dfb687"]));
    e(36, 75, 20, 13, shadow, -0.45);
    e(35, 70, 21, 14, sphere(37, 56, 30, [light, mid, shadow]), -0.42);
    if (type === "Bourgeois") {
      for (let j = 0; j < 3; j++) e(54 + 10 * j, 17 - (j % 2) * 4, 5, 12, mid, (j - 1) * 0.52);
    } else if (type === "Hawk") {
      p(
        [
          [39, 31],
          [17, 8],
          [77, 21],
          [88, 39],
        ],
        mid,
      );
      p(
        [
          [38, 35],
          [12, 24],
          [55, 20],
        ],
        shadow,
      );
    } else if (type === "Retaliator") {
      p(
        [
          [39, 38],
          [32, 5],
          [61, 22],
          [94, 6],
          [91, 35],
        ],
        mid,
      );
    } else {
      e(53, 19, 17, 7, mid, 0.51);
      e(65, 17, 15, 6, light, 1.08);
    }
    e(67, 47, 40, 33, sphere(52, 26, 60, [light, mid, shadow]));
    e(81, 62, 24, 16, sphere(75, 50, 33, ["#fffef1", "#fff3d3", "#f3d9b2"]));
    if (type === "Assessor") e(68, 44, 37, 11, shadow, -0.05);
    for (const x of [62, 97]) {
      e(x, 45, 5.5, 7.8, "#17242b");
      e(x - 1.6, 42, 1.9, 2.4, "white");
    }
    if (type === "Hawk") {
      p(
        [
          [48, 30],
          [71, 35],
          [70, 41],
          [51, 36],
        ],
        "#742e23",
      );
      p(
        [
          [87, 35],
          [103, 29],
          [102, 35],
          [88, 40],
        ],
        "#742e23",
      );
    }
    p(
      [
        [76, 57],
        [86, 69],
        [104, 58],
      ],
      "#dc651c",
    );
    p(
      [
        [74, 57],
        [86, 48],
        [106, 58],
      ],
      "#ffb821",
    );
    return canvas;
  }
  const icons = Object.fromEntries(Flock.types.map((t) => [t, bird(t)]));

  function ocean(c, w, h) {
    const g = c.createLinearGradient(0, 0, w * 0.5, h);
    g.addColorStop(0, "#a3ecea");
    g.addColorStop(0.46, "#5bd4e0");
    g.addColorStop(1, "#34a9cd");
    c.fillStyle = g;
    c.fillRect(0, 0, w, h);
    const { ellipse: e, polygon: p } = paint(c);
    const r = Flock.randomStream(77);
    for (let i = 0; i < (w * h) / 2450; i++) {
      const x = r() * w,
        y = r() * h,
        k = 4 + r() * 39;
      p(
        [
          [x - k, y],
          [x, y - k * 0.22],
          [x + k, y],
          [x + k * 0.15, y + k * 0.18],
        ],
        r() < 0.5 ? "#1388bb0b" : "#eaffff0f",
      );
    }
    for (let i = 0; i < (w * h) / 4200; i++) {
      const x = r() * w,
        y = r() * h,
        k = 2 + r() * 13;
      e(x, y, k, 0.55 + r() * 0.9, "#effffd66");
      if (i % 3 === 0) e(x + k * 0.7, y - 4, k * 0.42, 0.8, "#effffd77");
      if (i % 6 === 0) {
        p(
          [
            [x - 4, y],
            [x - 1, y - 1],
            [x, y - 6],
            [x + 1, y - 1],
            [x + 4, y],
            [x + 1, y + 1],
            [x, y + 6],
            [x - 1, y + 1],
          ],
          "#f4ffffcc",
        );
      }
    }
    // Small schools below the surface.
    for (const [x, y] of [
      [0.14, 0.24],
      [0.24, 0.82],
      [0.8, 0.18],
      [0.93, 0.75],
    ]) {
      for (let j = 0; j < 6; j++) {
        const a = x * w + r() * 54,
          b = y * h + r() * 25;
        e(a, b, 5, 1.7, "#047da540", -0.2);
        p(
          [
            [a + 3, b],
            [a + 8, b - 4],
            [a + 8, b + 1],
          ],
          "#047da540",
        );
      }
    }
  }

  function renderer(canvas) {
    const c = canvas.getContext("2d");
    const { ellipse: e, polygon: p } = paint(c);
    const homeAngle = 0.43;
    let angle = homeAngle,
      zoom = 1,
      map,
      hits = [],
      scale,
      cx,
      cy,
      w,
      h,
      pixel;
    let cos, sin, latest, drag;
    const tilt = 0.68;
    function project(x, y, z = 0) {
      return [cx + scale * (x * cos - y * sin), cy + scale * ((x * sin + y * cos) * tilt - z)];
    }
    function coast(t) {
      const a = Math.cos(t),
        b = Math.sin(t);
      const n = (a ** 6 + b ** 6) ** (-1 / 6);
      return n * (0.596 + 0.021 * Math.sin(t * 7) + 0.012 * Math.cos(t * 13) + 0.009 * Math.sin(t * 27));
    }

    function build() {
      cos = Math.cos(angle);
      sin = Math.sin(angle);
      map = document.createElement("canvas");
      map.width = canvas.width;
      map.height = canvas.height;
      const ctx = map.getContext("2d");
      ctx.scale(pixel, pixel);
      const { ellipse: oval, polygon: poly } = paint(ctx);
      ocean(ctx, w, h);
      const rand = Flock.randomStream(2049);
      const pick = (arr) => arr[Math.floor(rand() * arr.length)];
      const segments = 112;
      const shape = Array.from({ length: segments }, (_, i) => {
        const t = (tau * i) / segments;
        return { x: Math.cos(t), y: Math.sin(t), d: coast(t), v: rand() };
      });
      const ring = (radius, height, rough = 0) =>
        shape.map(({ x, y, d, v }) => {
          const length = d * radius + rough * v;
          return project(x * length, y * length, height);
        });
      // Refracted shallows, foam, sand, exposed cliff faces, turf.
      poly(ring(1.23, -0.074, 0.03), "#53e1d94f");
      poly(ring(1.17, -0.074, 0.025), "#83f5da83");
      poly(ring(1.11, -0.074, 0.018), "#dffff6bc", 2);
      poly(ring(1.084, -0.074, 0.024), "#edfff4");
      poly(ring(1.072, -0.072, 0.022), "#f7d582");
      poly(ring(1.063, -0.066, 0.018), "#ffe6a2");
      poly(ring(1.026, -0.058, 0.01), "#d99d57");
      const high = ring(1, -0.005),
        base = ring(1.012, -0.059, 0.007);
      const sides = shape.map((s, i) => i).sort((a, b) => high[a][1] - high[b][1]);
      for (const i of sides) {
        const j = (i + 1) % segments;
        const shade = shape[i].x * cos - shape[i].y * sin + rand() * 0.45;
        poly(
          [high[i], high[j], base[j], base[i]],
          shade < 0 ? pick(["#efb55d", "#e9ac5b", "#f9c571"]) : pick(["#c87946", "#d48c45", "#db9750"]),
        );
      }
      poly(ring(1, -0.025), "#8caa38");
      poly(ring(1, -0.016), "#9bc746");
      const lawn = ring(1, 0);
      const grass = ctx.createLinearGradient(
        cx - scale * 0.4,
        cy - scale * 0.36,
        cx + scale * 0.4,
        cy + scale * 0.4,
      );
      grass.addColorStop(0, "#d1e86f");
      grass.addColorStop(0.5, "#b5df60");
      grass.addColorStop(1, "#8ac943");
      poly(lawn, grass);
      ctx.save();
      ctx.clip();
      for (let i = 0; i < 400; i++) {
        const u = (rand() - 0.5) * 1.4,
          v = (rand() - 0.5) * 1.4,
          k = 0.02 + rand() * 0.082;
        poly(
          [
            project(u - k, v),
            project(u, v - k * 0.46),
            project(u + k, v),
            project(u + k, v + 0.036),
            project(u, v + k),
            project(u - k, v + 0.02),
          ],
          pick(["#fff67d25", "#fafa9333", "#5eb73418"]),
        );
      }
      const unit = scale / 680;
      for (let i = 0; i < 1850; i++) {
        const [x, y] = project((rand() - 0.5) * 1.4, (rand() - 0.5) * 1.4);
        const k = unit * (1 + rand() * 2.2);
        oval(x, y, k * 1.45, k * 0.5, pick(["#559e3738", "#e2f98788"]));
        if (i % 5 === 0) {
          poly(
            [
              [x, y],
              [x - k, y - k * 1.7],
              [x + k * 0.33, y - k * 0.66],
              [x + k, y - k * 2],
              [x + k, y],
            ],
            "#63a42999",
          );
        }
        if (i % 17 === 0) {
          for (let j = 0; j < 3; j++)
            oval(
              x + unit * rand() * 13,
              y + unit * rand() * 8,
              unit * 2.35,
              unit * 1.8,
              pick(["#fff5b0", "#fffce9", "#ffcf29"]),
            );
        }
      }
      ctx.restore();

      function rock(x, y, k) {
        oval(x + k * 0.29, y, k * 1.2, k * 0.46, "#374c4930");
        poly(
          [
            [x - k, y],
            [x - k * 0.7, y - k * 0.75],
            [x, y - k],
            [x + k * 0.7, y - k * 0.64],
            [x + k, y],
            [x + 0.12 * k, y + 0.23 * k],
          ],
          "#839792",
        );
        poly(
          [
            [x - k * 0.7, y - k * 0.75],
            [x, y - k],
            [x + k * 0.7, y - k * 0.64],
            [x, y - k * 0.37],
          ],
          "#c0c6a9",
        );
        poly(
          [
            [x, y - k * 0.37],
            [x + k * 0.7, y - k * 0.64],
            [x + k, y],
            [x + 0.12 * k, y + 0.23 * k],
          ],
          "#516866",
        );
      }
      function tree(x, y, k, v) {
        ctx.fillStyle = "#734625";
        ctx.fillRect(x - k * 0.094, y - 0.75 * k, k * 0.19, 0.75 * k);
        ctx.fillStyle = "#a6652e";
        ctx.fillRect(x - k * 0.094, y - 0.75 * k, k * 0.07, 0.75 * k);
        const shades =
          v < 0.5
            ? ["#104f43", "#127251", "#209448", "#73bb39"]
            : ["#1b6542", "#31863d", "#55aa32", "#a3d842"];
        for (let i = 0; i < 3; i++) {
          const base = y - (0.23 + i * 0.31) * k,
            top = base - (0.78 - i * 0.04) * k,
            r = k * (0.55 - i * 0.098);
          const peak = [x - k * 0.04, top];
          poly(
            [
              [x - r, base],
              [x - r * 0.28, base + r * 0.24],
              [x + r * 0.48, base + r * 0.15],
              [x + r, base],
              peak,
            ],
            shades[0],
          );
          poly([[x - r, base], [x - r * 0.32, base + r * 0.19], peak], shades[3]);
          poly([[x - r * 0.32, base + r * 0.19], [x + r * 0.41, base + r * 0.09], peak], shades[2]);
          poly([[x + r * 0.41, base + r * 0.09], [x + r, base], peak], shades[1]);
        }
      }
      const objects = [];
      for (let i = 0; i < 130; i++) {
        const t = rand() * tau,
          d = coast(t) - 0.004 - rand() * 0.044;
        const u = Math.cos(t) * d,
          v = Math.sin(t) * d;
        if (Math.max(Math.abs(u), Math.abs(v)) < 0.525) continue;
        const [x, y] = project(u, v);
        const back = y < cy;
        const patch = Math.sin(t * 11) + Math.cos(t * 6);
        if (patch < -0.65) continue;
        const size = (0.021 + rand() * 0.043) * (back ? 1.13 : 0.77) * scale;
        objects.push({ x, y, k: size, v: rand(), pine: rand() < (back ? 0.76 : 0.47) });
      }
      for (let i = 0; i < 38; i++) {
        const t = rand() * tau,
          d = coast(t) * 1.16 + rand() * 0.09;
        const [x, y] = project(Math.cos(t) * d, Math.sin(t) * d, -0.075);
        const k = scale * (0.005 + rand() * 0.019);
        oval(x, y + k * 0.22, k * 1.4, k * 0.55, "#eafffac2");
        rock(x, y, k);
      }
      objects.sort((a, b) => a.y - b.y);
      for (const { x, y, k, pine } of objects)
        if (pine) oval(x + k * 0.46, y + k * 0.13, k * 0.92, k * 0.37, "#34651642", 0.22);
      for (const { x, y, k, pine, v } of objects) {
        if (pine) tree(x, y, k, v);
        else rock(x, y, k * 0.47);
      }
    }

    function grain(x, y, k) {
      e(x, y + k * 0.32, k * 0.8, k * 0.37, "#8f642955");
      for (const [dx, dy] of [
        [-0.36, 0],
        [0.34, 0],
        [0, -0.4],
      ]) {
        const a = x + k * dx,
          b = y + k * dy;
        e(a, b, k * 0.48, k * 0.48, "#b75912");
        e(a, b - 0.12 * k, k * 0.44, k * 0.41, "#ffab0c");
        e(a - 0.13 * k, b - 0.23 * k, k * 0.21, k * 0.16, "#fff577");
        p(
          [
            [a, b - k * 0.4],
            [a - k * 0.17, b - k * 0.81],
            [a + k * 0.22, b - k * 0.49],
          ],
          "#47842c",
        );
      }
    }
    function patchEncounters(trips, phase) {
      if (phase < 0.34 || phase > 0.72 || !trips.length) return [];
      const groups = new Map();
      for (const trip of trips) {
        let list = groups.get(trip.target);
        if (!list) groups.set(trip.target, (list = []));
        list.push(trip);
      }
      const list = [];
      for (const [point, arrivals] of groups) {
        if (arrivals.length < 2) continue;
        const ordered = [...arrivals].sort((x, y) => x.time - y.time);
        const a = ordered[0].bird,
          b = ordered[1].bird;
        const [actA, actB] = Flock.actions(a, b);
        const kind = !actA && !actB ? "share" : actA !== actB ? "yield" : "fight";
        list.push({ point, a, b, actA, kind });
      }
      return list;
    }
    function drawMarker(item, spot, k, phase, focusStrategy, layer) {
      const { point, a, b, actA, kind } = item;
      if (layer === "ground" && kind !== "share") return;
      if (layer === "over" && kind === "share") return;
      const [px, py] = spot(point);
      const env = Math.sin(((phase - 0.34) / 0.38) * Math.PI);
      const dim = focusStrategy && a.type !== focusStrategy && b.type !== focusStrategy ? 0.22 : 1;
      const alpha = (0.28 + 0.72 * Math.max(0, env)) * dim;
      const mr = Math.max(8, k * 1.45);
      c.save();
      c.globalAlpha = alpha;
      if (kind === "share") {
        const rx = mr * (1.28 + 0.14 * env),
          ry = rx * 0.56;
        c.beginPath();
        c.ellipse(px, py + k * 0.08, rx, ry, 0, 0, tau);
        c.fillStyle = "#92ffce29";
        c.fill();
        c.lineWidth = Math.max(1.4, mr * 0.15);
        c.strokeStyle = "#6bf2c2";
        c.stroke();
        c.beginPath();
        c.ellipse(px, py + k * 0.08, rx * 0.76, ry * 0.76, 0, 0, tau);
        c.lineWidth = Math.max(1.1, mr * 0.11);
        c.strokeStyle = "#ffe578";
        c.stroke();
      } else if (kind === "fight") {
        const my = py - k * 0.42;
        const glow = c.createRadialGradient(px, my, 0, px, my, mr * 1.15);
        glow.addColorStop(0, "#ff8b4755");
        glow.addColorStop(1, "#ff5c3300");
        c.fillStyle = glow;
        c.beginPath();
        c.arc(px, my, mr * 1.15, 0, tau);
        c.fill();
        c.translate(px, my);
        c.rotate(Math.PI / 4 + Math.sin(phase * 36) * 0.08);
        const arm = mr * (0.72 + 0.18 * env);
        c.lineCap = "round";
        for (const [color, lw] of [
          ["#ff5c36", Math.max(2.2, mr * 0.25)],
          ["#ffd36a", Math.max(1.1, mr * 0.11)],
        ]) {
          c.strokeStyle = color;
          c.lineWidth = lw;
          c.beginPath();
          c.moveTo(-arm, 0);
          c.lineTo(arm, 0);
          c.moveTo(0, -arm);
          c.lineTo(0, arm);
          c.stroke();
        }
        c.fillStyle = "#fff4b8";
        for (const [sx, sy] of [
          [arm * 1.28, 0],
          [-arm * 1.28, 0],
          [0, arm * 1.28],
          [0, -arm * 1.28],
        ]) {
          c.beginPath();
          c.arc(sx, sy, Math.max(1.1, mr * 0.1), 0, tau);
          c.fill();
        }
      } else {
        const claimer = actA ? a : b,
          yielder = actA ? b : a;
        const [cx0, cy0] = spot(claimer),
          [yx0, yy0] = spot(yielder);
        const dx = yx0 - cx0 || px - cx0,
          dy = yy0 - cy0 || py - cy0;
        const theta = dx || dy ? Math.atan2(dy, dx) : 0;
        const my = py - k * 0.35;
        const s = mr * (0.85 + 0.18 * env);
        c.translate(px, my);
        c.rotate(theta);
        p(
          [
            [-s * 0.65, -s * 0.56],
            [s * 0.98, 0],
            [-s * 0.65, s * 0.56],
            [-s * 0.24, 0],
          ],
          "#ffcb47",
        );
        p(
          [
            [-s * 0.34, -s * 0.28],
            [s * 0.72, 0],
            [-s * 0.34, s * 0.28],
            [-s * 0.12, 0],
          ],
          "#fff7c2",
        );
      }
      c.restore();
    }
    function draw(world, trips, phase = 0, focusStrategy = null) {
      latest = [world, trips, phase, focusStrategy];
      const box = canvas.parentElement.getBoundingClientRect();
      const stage = document.querySelector(".workspace").getBoundingClientRect();
      const d = Math.min(2, window.devicePixelRatio || 1);
      const nextX = stage.width * (box.width <= 900 ? 0.49 : 0.515),
        nextY = stage.height * (box.width <= 900 ? 0.5 : 0.465);
      if (box.width !== w || box.height !== h || pixel !== d || cx !== nextX || cy !== nextY) {
        w = box.width;
        h = box.height;
        pixel = d;
        cx = nextX;
        cy = nextY;
        canvas.width = w * d;
        canvas.height = h * d;
        scale = Math.min(stage.width * (w <= 900 ? 0.558 : 0.542), (stage.height - 142) * 0.766) * zoom;
        map = null;
      }
      if (!map) build();
      c.setTransform(1, 0, 0, 1, 0, 0);
      c.drawImage(map, 0, 0);
      c.scale(d, d);
      const spot = (pt) => project(pt.x - 0.5, pt.y - 0.5);
      const k = Math.max(4, Math.min(14, scale * 0.015));
      for (const pt of world.food) grain(...spot(pt), k);
      const encounters = patchEncounters(trips, phase);
      for (const item of encounters) drawMarker(item, spot, k, phase, focusStrategy, "ground");
      const maxTime = trips.reduce((m, t) => Math.max(m, t.time), 0.001);
      const clock = Math.min(phase, 1 - phase) * 2.5;
      const dense = world.birds.length > 260;
      const radius = dense
        ? Math.max(3, scale * 0.006)
        : Math.min(28, Math.max(7, scale * 0.031 * Math.min(1, Math.sqrt(70 / trips.length))));
      hits = trips.map(({ bird: b, target, time }) => {
        const f = phase === 0 ? 0 : Math.min(1, (clock * maxTime) / Math.max(0.000001, time));
        const [x, y] = spot({ x: b.x + (target.x - b.x) * f, y: b.y + (target.y - b.y) * f });
        const moving = f > 0 && f < 1;
        const hop = moving ? radius * 0.46 * Math.abs(Math.sin(phase * 26 + b.id)) : 0;
        const left = moving ? spot(target)[0] < x !== phase > 0.5 : x > cx;
        return { x, y, b, left, hop, r: radius * (0.86 + 0.14 * b.size) };
      });
      // A few screen-space relaxation passes keep family groups legible.
      if (!dense)
        for (let pass = 0; pass < 6; pass++) {
          for (let i = 0; i < hits.length; i++)
            for (let j = 0; j < i; j++) {
              const a = hits[i],
                b = hits[j],
                dx = a.x - b.x,
                dy = a.y - b.y;
              const gap = (a.r + b.r) * 0.8;
              if (Math.abs(dx) > gap || Math.abs(dy) > gap) continue;
              const dist = Math.sqrt(dx * dx + dy * dy);
              if (dist >= gap) continue;
              const push = (gap - dist) * 0.49;
              const px = dist ? (push * dx) / dist : push,
                py = dist ? (push * dy) / dist : 0;
              a.x += px;
              b.x -= px;
              a.y += py;
              b.y -= py;
            }
        }
      hits.sort(
        (a, b) =>
          (focusStrategy ? Number(a.b.type === focusStrategy) - Number(b.b.type === focusStrategy) : 0) ||
          a.y - b.y,
      );
      for (const { x, y, b, r } of hits) {
        const dimmed = focusStrategy && b.type !== focusStrategy;
        if (dimmed) {
          c.save();
          c.globalAlpha = 0.22;
        }
        if (dense) {
          e(x, y, r, r, plumage[b.type][2]);
          e(x, y - 1, r * 0.79, r * 0.79, plumage[b.type][1]);
        } else e(x + r * 0.26, y, r * 0.92, r * 0.37, "#425a2966", 0.09);
        if (dimmed) c.restore();
      }
      if (!dense)
        for (const { x, y, b, r, left, hop } of hits) {
          c.save();
          if (focusStrategy && b.type !== focusStrategy) c.globalAlpha = 0.22;
          c.translate(x, y - hop);
          if (left) c.scale(-1, 1);
          c.drawImage(icons[b.type], -r, -r * 1.68, r * 2, r * 1.875);
          c.restore();
        }
      for (const item of encounters) drawMarker(item, spot, k, phase, focusStrategy, "over");
    }
    function inspect(x, y) {
      return hits.findLast((p) => Math.abs(p.x - x) < p.r && Math.abs(p.y - p.r * 0.72 - y) < p.r)?.b;
    }
    function updateCamera(nextZoom, nextAngle) {
      zoom = Math.min(2, Math.max(0.7, nextZoom));
      angle = nextAngle;
      w = null;
      draw(...latest);
    }
    canvas.addEventListener("pointerdown", (event) => {
      drag = { x: event.clientX, angle };
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (drag) updateCamera(zoom, drag.angle + (event.clientX - drag.x) * 0.008);
    });
    canvas.addEventListener("lostpointercapture", () => (drag = null));
    canvas.addEventListener(
      "wheel",
      (e) => {
        if (w <= 900 && !document.body.classList.contains("expanded")) return;
        e.preventDefault();
        updateCamera(zoom * Math.exp(-e.deltaY * 0.001), angle);
      },
      { passive: false },
    );
    return {
      draw,
      inspect,
      zoomBy: (f) => updateCamera(zoom * f, angle),
      home: () => updateCamera(1, homeAngle),
    };
  }
  return { renderer, bird };
})();
