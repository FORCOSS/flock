"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const { World, defaults, types } = Flock;
  const colors = ["#69bfff", "#ff805c", "#ffcd4c", "#c698ff", "#42e6b9"];
  const rules = [
    "Always peaceful. Shares or yields.",
    "Always aggressive. Takes food or fights.",
    "Defends the food only when first to arrive.",
    "Starts peaceful and answers aggression in kind.",
    "Challenges opponents of equal or smaller size.",
  ];
  const paths = {
    lab: "M9 3H15M10 3V10L4 19Q3 21 6 21H18Q21 21 20 19L14 10V3M8 14H16",
    plus: "M12 5V19M5 12H19",
    minus: "M5 12H19",
    home: "M4 10L12 3L20 10V20H15V14H9V20H4Z",
    trend: "M3 18L9 11L13 15L21 6M15 6H21V12",
    book: "M12 6Q7 3 2 5V19Q7 17 12 20Q17 17 22 19V5Q17 3 12 6V20",
    download: "M12 3V15M7 10L12 15L17 10M4 15V20H20V15",
    expand: "M4 9V4H9M15 4H20V9M20 15V20H15M9 20H4V15",
    shrink: "M9 4V9H4M15 4V9H20M15 20V15H20M9 20V15H4",
    play: "M6 4L20 12L6 20Z",
    pause: "M6 4H9V20H6ZM15 4H18V20H15Z",
    step: "M4 5L15 12L4 19ZM19 5V19",
    tune: "M3 7H6M10 7H21M3 17H14M18 17H21M10 7A2 2 0 1 1 6 7A2 2 0 1 1 10 7M18 17A2 2 0 1 1 14 17A2 2 0 1 1 18 17",
    dice: "M7 3H17Q21 3 21 7V17Q21 21 17 21H7Q3 21 3 17V7Q3 3 7 3M7 7h.5M16.5 7h.5M12 12h.5M7 17h.5M16.5 17h.5",
    right: "M9 5L16 12L9 19",
    close: "M6 6L18 18M6 18L18 6",
    reset: "M4 11A8 8 0 1 1 6 18M4 5V11H10",
    link: "M10 14L14 10M7.5 11.5L5 14A3.5 3.5 0 0 0 10 19L12.5 16.5M16.5 12.5L19 10A3.5 3.5 0 0 0 14 5L11.5 7.5",
  };
  function icon(key) {
    const fill = ["play", "pause"].includes(key) ? "currentColor" : "none";
    return `<svg aria-hidden="true" viewBox="0 0 24 24" fill="${fill}" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[key]}"/></svg>`;
  }
  document
    .querySelectorAll("[data-icon]")
    .forEach((el) => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));
  const meadow = Meadow.renderer($("meadow"));
  const demo = { ...defaults, resources: 50, value: 1.2 };
  const presets = {
    demo,
    expensive: { ...defaults, population: 40, resources: 20, value: 2, cost: 6, seed: 5, days: 100 },
    frenzy: { ...defaults, population: 40, resources: 20, value: 3, cost: 1.5, seed: 5, days: 100 },
    assessor: {
      ...defaults,
      enabled: ["Dove", "Hawk", "Assessor"],
      sizeNoise: 0.18,
      sizeCost: 0.08,
      days: 150,
    },
    mutation: { ...defaults, mutation: 0.08, mix: "random", days: 160 },
  };
  const traitColors = { size: "#ffd166", speed: "#62e7ff" };
  let initialFeatures = null,
    longForecast = null;
  const ranges = [
    ["population", "Initial population", 1, 2000, 1],
    ["resources", "Daily resources", 1, 300, 1],
    ["value", "Resource value", 1, 4, 0.1, "V"],
    ["cost", "Conflict cost", 1.5, 6, 0.1, "C"],
    ["days", "Forecast day", 80, 200, 1],
    ["mutation", "Strategy mutation", 0, 0.1, 0.005],
    ["threshold", "Reproduction threshold", 2, 3, 0.01],
    ["sizeNoise", "Size mutation SD", 0.05, 0.2, 0.001],
    ["speedNoise", "Speed mutation SD", 0.05, 0.2, 0.001],
    ["sizeCost", "Size upkeep factor", 0.05, 0.3, 0.001],
    ["speedCost", "Speed upkeep factor", 0.05, 0.3, 0.001],
  ];
  const checks = [];
  let world,
    history,
    traitHistory,
    lastEvents = [],
    trips,
    selection,
    playing = false,
    phase = 0,
    speed = 1,
    last = 0;
  let viewMode = "count",
    focusStrategy = null,
    hoverDay = null,
    report,
    mcTimer = null,
    mcRunId = 0,
    shareNoticeTimer;
  for (const [key, label, min, max, step, symbol] of ranges) {
    const attrs = `min="${min}" max="${max}" step="${step}"`;
    const el = document.createElement("div");
    el.className = "range";
    el.innerHTML = `<label for="${key}">${label}${symbol ? `<small>${symbol}</small>` : ""}</label>
      <input id="${key}" type="number" ${attrs} required>
      <input id="${key}Range" aria-label="${label} slider" type="range" ${attrs}>`;
    $(["population", "resources", "value", "cost", "days"].includes(key) ? "ranges" : "advanced").append(
      el,
    );
    $(key + "Range").oninput = (e) => ($(key).value = e.target.value);
  }
  function syncFocus() {
    const rows = $("rows");
    rows.classList.toggle("filtered", Boolean(focusStrategy));
    [...rows.children].forEach((row) => {
      row.setAttribute("aria-pressed", String(row.dataset.strategy === focusStrategy));
    });
  }
  types.forEach((type, i) => {
    const row = document.createElement("div");
    row.className = "row";
    row.setAttribute("role", "button");
    row.setAttribute("tabindex", "0");
    row.setAttribute("aria-pressed", "false");
    row.dataset.strategy = type;
    row.innerHTML = `<span>${type}</span><div class="bar"><i style="background:${colors[i]}"></i></div><b></b><small></small>`;
    row.prepend(Meadow.bird(type));
    const toggleFocus = () => {
      focusStrategy = focusStrategy === type ? null : type;
      syncFocus();
      drawScene();
      chart();
    };
    row.onclick = toggleFocus;
    row.onkeydown = (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        e.stopPropagation();
        toggleFocus();
      }
    };
    $("rows").append(row);
    for (const group of ["rules", "options"]) {
      const rule = document.createElement(group === "rules" ? "div" : "label");
      rule.className = "rule";
      rule.innerHTML = `<div><b>${type}</b>${rules[i]}</div>`;
      rule.prepend(Meadow.bird(type));
      if (group === "options") {
        const check = document.createElement("input");
        check.type = "checkbox";
        check.onchange = () => ($("saveMix").disabled = !checks.some((c) => c.checked));
        checks.push(check);
        rule.prepend(check);
      }
      $(group).append(rule);
    }
  });

  const configKeys = [
    "population",
    "resources",
    "value",
    "cost",
    "seed",
    "days",
    "mix",
    "mutation",
    "threshold",
    "sizeNoise",
    "speedNoise",
    "sizeCost",
    "speedCost",
  ];
  function sameConfig(a, b) {
    const canon = (list) => types.filter((t) => list.includes(t)).join(",");
    return (
      canon(a.enabled) === canon(b.enabled) &&
      configKeys.every((k) => Number(a[k]) === Number(b[k]) || String(a[k]) === String(b[k]))
    );
  }
  function syncPreset(cfg) {
    const match = Object.entries(presets).find(([, p]) => sameConfig(cfg, p));
    $("preset").value = match ? match[0] : "custom";
  }
  function showSettings(cfg) {
    selection = { enabled: cfg.enabled, mix: cfg.mix };
    for (const [key] of ranges) $(key).value = cfg[key];
    $("seed").value = cfg.seed;
    refresh();
  }
  function options() {
    const cfg = { ...selection, seed: $("seed").valueAsNumber };
    for (const [key] of ranges) cfg[key] = $(key).valueAsNumber;
    return cfg;
  }
  function dirty() {
    return Object.entries(options()).some(([k, v]) => String(world.config[k]) !== String(v));
  }
  function refresh() {
    for (const [key, , min, max] of ranges) {
      const slider = $(key + "Range");
      slider.value = $(key).value;
      slider.style.setProperty("--progress", ((slider.value - min) / (max - min)) * 100 + "%");
    }
    $("mixInfo").textContent =
      selection.enabled.length + " of 5 · " + (selection.mix === "equal" ? "Equal" : "Random");
    syncPreset(options());
    const pending = dirty() && !$("settings").hidden;
    if (pending) pause();
    $("experiment").classList.toggle("dirty", dirty());
    $("restart").innerHTML = icon("reset") + (pending ? "Apply & restart" : "Restart simulation");
    $("play").disabled = $("step").disabled = pending || !world.birds.length;
  }
  function applyPreset() {
    const cfg = presets[$("preset").value];
    if (!cfg) return;
    $("shareStatus").textContent = "";
    showSettings(cfg);
  }
  $("settings").oninput = (e) => {
    if (e.target === $("preset")) return applyPreset();
    $("shareStatus").textContent = "";
    refresh();
  };
  $("preset").onchange = applyPreset;
  $("defaults").onclick = () => {
    $("shareStatus").textContent = "";
    showSettings(demo);
  };
  async function copyText(text) {
    if (navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch {}
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.cssText = "position:fixed;opacity:0;pointer-events:none";
    document.body.append(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch {}
    ta.remove();
    return ok;
  }
  $("shareLink").onclick = async () => {
    const url = location.href.split("?")[0] + "?" + Flock.configToQuery(options());
    await copyText(url);
    $("shareStatus").textContent = "Link copied";
    clearTimeout(shareNoticeTimer);
    shareNoticeTimer = setTimeout(() => {
      if ($("shareStatus").textContent === "Link copied") $("shareStatus").textContent = "";
    }, 2500);
  };
  $("dice").onclick = () => {
    $("seed").value = crypto.getRandomValues(new Uint32Array(1))[0];
    refresh();
  };
  $("choose").onclick = () => {
    checks.forEach((c, i) => (c.checked = selection.enabled.includes(types[i])));
    $("saveMix").disabled = false;
    $("randomMix").checked = selection.mix === "random";
    $("strategies").returnValue = "";
    $("strategies").showModal();
  };
  $("strategies").onclose = () => {
    if ($("strategies").returnValue !== "save") return;
    selection = {
      enabled: types.filter((_, i) => checks[i].checked),
      mix: $("randomMix").checked ? "random" : "equal",
    };
    refresh();
  };
  function tab(edit) {
    $("summary").hidden = edit;
    $("settings").hidden = !edit;
    $("overview").setAttribute("aria-pressed", !edit);
    $("experiment").setAttribute("aria-pressed", edit);
    if (edit) pause();
    else {
      chart();
    }
    refresh();
  }
  $("overview").onclick = () => tab(false);
  $("experiment").onclick = () => tab(true);
  $("replay").onclick = () => {
    start(world.config, 0);
    tab(false);
  };
  $("details").onclick = () => $("reportButton").click();
  $("zoomIn").onclick = () => meadow.zoomBy(1.16);
  $("zoomOut").onclick = () => meadow.zoomBy(1 / 1.16);
  $("home").onclick = () => meadow.home();
  function horizon(index) {
    $("longView").hidden = index !== 0;
    $("shortView").hidden = $("groupView").hidden = index !== 1;
    $("pairView").hidden = index !== 2;
  }
  group("horizons", (_, i) => horizon(i));

  function ensureLongForecast() {
    if (!longForecast && typeof LongModel !== "undefined" && initialFeatures) {
      longForecast = Dominance.forecast(LongModel, initialFeatures);
    }
    return longForecast;
  }
  function cancelMonteCarlo(clearResult = false) {
    const active = mcTimer !== null;
    mcRunId++;
    if (active) {
      clearTimeout(mcTimer);
      mcTimer = null;
    }
    $("monteCarlo").disabled = typeof LongModel === "undefined";
    $("monteCarlo").textContent = "Run 25 seeds";
    if (clearResult || active) {
      $("mcResult").hidden = true;
      $("mcResult").innerHTML = "";
    }
  }
  function renderMcResult(wins, completed, totalRuns, extinct, days, scores, enabled) {
    const pct = (v) => (100 * v).toFixed(1) + "%";
    const el = $("mcResult");
    el.hidden = false;
    if (completed < totalRuns) {
      el.innerHTML = `<p class="mcProgress">Running ${totalRuns}-seed Monte Carlo… ${completed} / ${totalRuns}</p>`;
      return;
    }
    el.innerHTML =
      '<div class="mcHead"><span>Strategy</span><span>ML forecast</span><span>25-seed win %</span></div>';
    for (const i of [0, 1, 2, 3, 4]
      .filter((i) => enabled.includes(types[i]))
      .sort((a, b) => wins[b] - wins[a] || scores[b] - scores[a])) {
      const winRate = wins[i] / totalRuns,
        mlRate = scores[i];
      const row = document.createElement("div");
      row.className = "mcRow";
      row.innerHTML = `<span>${types[i]}</span><b>${pct(mlRate)}</b><b>${pct(winRate)} <small>(${wins[i]}/${totalRuns})</small></b><div class="mcBars"><i class="ml" style="width:${100 * mlRate}%"></i><i class="obs" style="background:${colors[i]};width:${100 * winRate}%"></i></div>`;
      row.firstChild.prepend(Meadow.bird(types[i]));
      el.append(row);
    }
    if (extinct > 0) {
      const note = document.createElement("p");
      note.className = "mcExtinct";
      note.textContent = `Extinct before day ${days}: ${extinct} of ${totalRuns} runs.`;
      el.append(note);
    }
  }
  function showDominance() {
    const forecast = ensureLongForecast();
    if (!forecast) {
      $("longTitle").textContent = "Dominance";
      $("longNote").textContent = "Loading dominance model…";
      $("longRanks").innerHTML = "";
      $("longResult").textContent = "";
      $("finish").hidden = true;
      $("monteCarlo").disabled = true;
      return;
    }
    $("monteCarlo").disabled = mcTimer !== null;
    const { days, resources, enabled } = world.config;
    const { scores, choices, confident, present } = forecast;
    const actual = Dominance.result(history, days);
    const lead = choices[0];
    const pct = (v) => (100 * v).toFixed(1) + "%";
    $("longTitle").textContent = "Dominance · Days " + (days - 9) + "–" + days;
    $("longNote").textContent =
      enabled.length === 1
        ? "Only " + enabled[0] + " can appear."
        : "Day-zero shortlist · " + choices.map((i) => types[i]).join(" or ");
    const cohort = LongResults["present_" + present];
    $("validation").textContent =
      cohort && resources >= 50
        ? `In ${cohort.n} held-out worlds starting with ${present} strategies present, the top choice was correct ${pct(cohort.accuracy)} of the time. The shortlist contained the winner in ${pct(cohort.set_coverage)} of runs. These are group results.`
        : "The competitive benchmark requires at least two starting strategies and 50–300 food patches.";
    const ranks = $("longRanks");
    ranks.innerHTML =
      '<div class="rank"><span>Strategy</span><span>Win chance</span><span>Mean share</span></div>';
    for (const i of [0, 1, 2, 3, 4]
      .filter((i) => enabled.includes(types[i]))
      .sort((a, b) => scores[b] - scores[a])) {
      const row = document.createElement("div");
      row.className = "rank";
      row.innerHTML = `<span>${types[i]}</span><b>${pct(scores[i])}</b><b>${actual ? pct(actual.shares[i]) : "–"}</b><div><i style="background:${colors[i]};width:${100 * scores[i]}%"></i></div>`;
      row.firstChild.prepend(Meadow.bird(types[i]));
      if (actual?.winner === i) row.children[2].style.color = "var(--lime)";
      ranks.append(row);
    }
    $("longResult").textContent = actual
      ? types[actual.winner] +
        " led by average share. " +
        (actual.winner === lead
          ? "The top forecast matched."
          : choices.includes(actual.winner)
            ? "The second choice matched."
            : "The shortlist missed.")
      : world.birds.length
        ? "The winner has the highest average share across the final ten days."
        : "The population died out before the forecast day.";
    $("finish").hidden = !!actual || !world.birds.length;
    $("finish").innerHTML = icon("step") + "Run to day " + days;
    $("scope").textContent =
      resources < 50
        ? "Below the training range of 50–300 food patches. Treat these estimates as exploratory."
        : enabled.length === 1
          ? "This result follows from the strategy selection."
          : present < 2
            ? "Only one strategy is present at the start. Mutation can introduce other enabled strategies."
            : (confident ? "High confidence. " : "Uncertain outcome. ") +
              "The forecast uses the initial world only and stays fixed during playback.";
  }
  $("finish").onclick = () => {
    phase = 0;
    while (world.day < world.config.days && world.birds.length) recordDay();
    pause();
    refresh();
    update();
    $("comparison").textContent = "";
    showLab();
  };
  $("monteCarlo").onclick = () => {
    const forecast = ensureLongForecast();
    if (!forecast) return;
    cancelMonteCarlo(true);
    const runId = ++mcRunId;
    const cfg = world.config;
    const totalRuns = 25,
      chunkSize = 5;
    const wins = [0, 0, 0, 0, 0];
    let extinct = 0,
      done = 0;
    $("monteCarlo").disabled = true;
    $("monteCarlo").textContent = `Running 0/${totalRuns}…`;
    renderMcResult(wins, 0, totalRuns, extinct, cfg.days, forecast.scores, cfg.enabled);
    function stepChunk() {
      if (runId !== mcRunId) return;
      const end = Math.min(totalRuns, done + chunkSize);
      for (let k = done; k < end; k++) {
        const w = new World({ ...cfg, seed: (cfg.seed + k) >>> 0 });
        const hist = [w.census()];
        while (w.day < cfg.days && w.birds.length) {
          w.batchDay();
          hist.push(w.census());
        }
        const res = Dominance.result(hist, cfg.days);
        if (res) wins[res.winner]++;
        else extinct++;
      }
      done = end;
      if (done < totalRuns) {
        $("monteCarlo").textContent = `Running ${done}/${totalRuns}…`;
        renderMcResult(wins, done, totalRuns, extinct, cfg.days, forecast.scores, cfg.enabled);
        mcTimer = setTimeout(stepChunk, 0);
      } else {
        mcTimer = null;
        $("monteCarlo").disabled = false;
        $("monteCarlo").textContent = "Run 25 seeds";
        renderMcResult(wins, done, totalRuns, extinct, cfg.days, forecast.scores, cfg.enabled);
      }
    }
    mcTimer = setTimeout(stepChunk, 0);
  };
  $("lab").addEventListener("close", () => cancelMonteCarlo(false));
  window.addEventListener("DOMContentLoaded", () => {
    ensureLongForecast();
    if ($("lab").open) showDominance();
  });

  function showLab() {
    showDominance();
    const { start, early, actual, leaders, profile, pair, outside } = Lab.analyze(
      world.config,
      history,
      trips,
    );
    const pct = (v) => Math.round(v * 100) + "%";
    const name = (bird) => bird.type + " #" + bird.id;
    const alternateRules = [
      "mutation",
      "threshold",
      "sizeCost",
      "speedCost",
      "sizeNoise",
      "speedNoise",
    ].some((key) => world.config[key] !== defaults[key]);
    $("labNote").textContent =
      world.config.enabled.length === 1
        ? "One strategy enabled. Its share among surviving birds is fixed."
        : "Model estimates for a single winner. " +
          (outside || alternateRules
            ? "This setup is outside the training range."
            : "The second estimate uses the first five days.");
    $("predictions").innerHTML =
      '<div class="forecast"><span>Strategy</span><span>Start</span><span>Day 5</span><span>Day 20*</span></div>';
    types.forEach((type, i) => {
      if (!world.config.enabled.includes(type)) return;
      const row = document.createElement("div");
      row.className = "forecast";
      row.innerHTML = `<span>${type}</span><b>${pct(start[i])}</b><b>${early ? pct(early[i]) : "–"}</b><b>${actual ? actual.counts[type] : "–"}</b>`;
      row.firstChild.prepend(Meadow.bird(type));
      if (leaders.includes(type)) row.lastChild.style.color = colors[i];
      $("predictions").append(row);
    });
    $("observed").textContent =
      "* Bird counts. " +
      (actual
        ? leaders.length === 0
          ? "Extinct"
          : leaders.length > 1
            ? "Tie between " + leaders.join(" and ")
            : leaders[0] + " led on day 20."
        : "Complete day 20 to check both forecasts.");
    $("pairTitle").textContent = "Next encounter · Day " + (world.day + 1);
    $("match").innerHTML = pair
      ? `<p>${name(pair.a)} arrives before ${name(pair.b)}.</p>
      <div class="odds">${["First wins", "Second wins", "Share"].map((label, i) => `<div>${label}<strong>${pct(pair.scores[i])}</strong></div>`).join("")}</div>
      <p>Expected gain for ${name(pair.a)} &nbsp; <b>${pair.gain.toFixed(2)}</b></p>`
      : "<p>No two birds are heading for the same food patch.</p>";
    $("trajectory").textContent = profile
      ? `Closest group among four learned from 20-day runs. Its typical leader share goes from ${pct(profile[0])} to ${pct(profile[12])}. Your run went from ${pct(Math.max(...Features.shares(history[0])))} to ${pct(Math.max(...Features.shares(actual)))}.`
      : "Complete day 20 to compare growth and concentration with other runs.";
    $("compare").disabled = !world.birds.length;
    $("compare").textContent = pair ? "Step & compare" : "Step one day";
    $("compare").onclick = () => {
      const result = advance();
      const event = pair && result.events.find((e) => e.ids[0] === pair.a.id && e.ids[1] === pair.b.id);
      if (event) {
        const outcome =
          event.kind === "share"
            ? "shared"
            : event.gains[0] > event.gains[1]
              ? "first won"
              : "second won";
        const best = pair.scores.indexOf(Math.max(...pair.scores));
        $("comparison").textContent =
          `Day ${world.day} · ${name(pair.a)} vs ${name(pair.b)}. Predicted ${["first win", "second win", "sharing"][best]}, observed ${outcome}. First bird’s energy change was ${event.gains[0].toFixed(2)} versus an estimate of ${pair.gain.toFixed(2)}.`;
      } else $("comparison").textContent = "No contest on day " + world.day + ".";
      showLab();
    };
  }
  $("labButton").onclick = () => {
    pause();
    tab(false);
    $("comparison").textContent = "";
    showLab();
    $("longTab").click();
    $("lab").showModal();
    $("lab").scrollTop = 0;
  };

  $("guideButton").onclick = () => {
    pause();
    $("guide").showModal();
  };
  for (const [id, cost] of [
    ["low", 1.5],
    ["high", 6],
  ]) {
    $(id).onclick = () => {
      $("guide").close();
      start({ population: 10, resources: 4, value: 3, seed: 5, cost }, 20);
      tab(false);
    };
  }
  $("reportButton").onclick = () => {
    pause();
    $("reportTitle").textContent = "Day " + world.day + " report";
    $("reportContent").innerHTML =
      report || "<p>The starting population is at home. Step forward to see the first encounters.</p>";
    $("report").showModal();
  };
  $("settings").onsubmit = (e) => {
    e.preventDefault();
    start(options(), 0);
    tab(false);
    document.querySelector("main").scrollIntoView();
  };

  function traitSnapshot(w) {
    const n = w.birds.length;
    let sizeSum = 0,
      speedSum = 0;
    const sums = Object.fromEntries(types.map((t) => [t, { size: 0, speed: 0, count: 0 }]));
    for (const b of w.birds) {
      sizeSum += b.size;
      speedSum += b.speed;
      const s = sums[b.type];
      s.size += b.size;
      s.speed += b.speed;
      s.count++;
    }
    const byType = Object.fromEntries(
      types.map((t) => {
        const { size, speed, count } = sums[t];
        return [t, count ? { meanSize: size / count, meanSpeed: speed / count, count } : null];
      }),
    );
    return {
      day: w.day,
      meanSize: n ? sizeSum / n : null,
      meanSpeed: n ? speedSum / n : null,
      byType,
    };
  }
  function notableEventsHtml(events) {
    const notable = events
      .filter((e) => e.kind === "fight" || e.kind === "yield")
      .sort((a, b) => {
        if (a.kind !== b.kind) return a.kind === "fight" ? -1 : 1;
        const spread = (e) => Math.abs(e.gains[0] - e.gains[1]);
        return spread(b) - spread(a);
      })
      .slice(0, 5);
    if (!notable.length) return "";
    const label = (b) => b.type + " #" + b.id;
    const fmt = (g) => (g > 0 ? "+" : "") + Number(g.toFixed(2));
    const items = notable
      .map((e) => {
        const [a, b] = e.birds;
        if (e.kind === "fight") {
          const winner = e.gains[0] >= e.gains[1] ? a : b;
          return `<li><b>Fight</b> · ${label(a)} vs ${label(b)} — ${label(winner)} won (${fmt(e.gains[0])} / ${fmt(e.gains[1])})</li>`;
        }
        const claimer = e.gains[0] >= e.gains[1] ? a : b;
        const other = claimer === a ? b : a;
        return `<li><b>Yield</b> · ${label(claimer)} claimed over ${label(other)} (${fmt(e.gains[0])} / ${fmt(e.gains[1])})</li>`;
      })
      .join("");
    return `<h3>Notable encounters</h3><ul class="events">${items}</ul>`;
  }
  function recordDay() {
    const participants = new Map(world.birds.map((b) => [b.id, b]));
    const result = world.step();
    if (!result) return;
    history.push(world.census());
    traitHistory.push(traitSnapshot(world));
    const { events, births, deaths } = result;
    lastEvents = events.map((e) => ({
      ...e,
      birds: e.ids.map((id) => {
        const b = participants.get(id);
        return { id, type: b.type, size: b.size };
      }),
    }));
    const count = (kind) => events.filter((e) => e.kind === kind).length;
    const late = participants.size - events.reduce((n, e) => n + e.ids.length, 0);
    const example =
      events.find((e) => e.kind === "fight") ?? events.find((e) => e.kind !== "solo") ?? events[0];
    const [a, b] = example.ids.map((id) => participants.get(id));
    const describe = (bird) => bird.type + " #" + bird.id;
    const outcome = {
      fight:
        "Both fought. The first bird had a " +
        Math.round((100 * a.size) / (a.size + (b?.size ?? 0))) +
        "% chance of winning.",
      share: "Both acted peacefully and shared the grain.",
      yield: "Only one bird acted aggressively and took the entire grain.",
      solo: "A lone bird collected the entire grain.",
    }[example.kind];
    report = `<p>${participants.size} birds set out. There were <b>${births} births</b> and <b>${deaths} deaths</b>. The day ended with ${world.birds.length} birds.</p>
      <h3>At the grain</h3><p>Solo visits · ${count("solo")}<br>Shared meals · ${count("share")}<br>Unopposed claims · ${count("yield")}<br>Fights · ${count("fight")}<br>Birds that arrived too late · ${late}</p>
      <h3>One example</h3><p>${describe(a)} arrived first. ${b ? describe(b) + " arrived second." : ""} ${outcome}</p>
      <p>Energy gained or lost before upkeep<br>${example.ids.map((id, i) => describe(participants.get(id)) + " · " + (example.gains[i] > 0 ? "+" : "") + Number(example.gains[i].toFixed(2))).join("<br>")}</p>
      ${notableEventsHtml(lastEvents)}`;
    return result;
  }

  function drawScene() {
    meadow.draw(world, trips, phase, focusStrategy);
  }
  function update() {
    trips = world.routes();
    const { day, total, counts } = history.at(-1);
    $("day").textContent = "Day " + day;
    $("total").textContent = total;
    const change = total - (history.at(-2)?.total ?? total);
    $("delta").textContent = day ? (change > 0 ? "+" : "") + change : "";
    $("delta").title = "Change since yesterday";
    $("delta").style.color = change < 0 ? "#ff9877" : "";
    $("foodCount").textContent = world.config.resources;
    [...$("rows").children].forEach((row, i) => {
      const count = counts[types[i]],
        percent = total ? (100 * count) / total : 0;
      row.querySelector("i").style.width = percent + "%";
      row.querySelector("b").textContent = count;
      row.querySelector("small").textContent = Math.round(percent) + "%";
    });
    $("birdTip").hidden = true;
    drawScene();
    chart();
  }
  function start(cfg, days) {
    cancelMonteCarlo(true);
    focusStrategy = null;
    syncFocus();
    world = new World(cfg);
    initialFeatures = Dominance.initial(world);
    longForecast = typeof LongModel !== "undefined" ? Dominance.forecast(LongModel, initialFeatures) : null;
    history = [world.census()];
    traitHistory = [traitSnapshot(world)];
    lastEvents = [];
    report = null;
    for (let i = 0; i < days && world.birds.length; i++) recordDay();
    phase = 0;
    hoverDay = null;
    pause();
    showSettings(world.config);
    update();
  }
  function advance() {
    phase = 0;
    const result = recordDay();
    if (!world.birds.length || world.day === world.config.days) {
      pause();
      refresh();
    }
    update();
    return result;
  }
  let frame;
  function playback() {
    $("state").textContent = !world.birds.length ? "Extinct" : playing ? "Running" : "Paused";
    $("state").classList.toggle("live", playing);
    $("play").innerHTML = icon(playing ? "pause" : "play");
    $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
    $("play").title = playing ? "Pause" : "Play";
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(frame);
    playback();
  }
  function tick(now) {
    phase += (Math.min(100, now - last) * speed) / 1300;
    last = now;
    if (phase >= 1) advance();
    else drawScene();
    if (playing) frame = requestAnimationFrame(tick);
  }
  $("play").onclick = () => {
    if (playing) return pause();
    playing = true;
    $("birdTip").hidden = true;
    playback();
    last = performance.now();
    frame = requestAnimationFrame(tick);
  };
  $("step").onclick = () => {
    pause();
    advance();
  };
  function group(id, action) {
    const buttons = [...$(id).children];
    buttons.forEach(
      (btn, i) =>
        (btn.onclick = () => {
          buttons.forEach((b) => b.setAttribute("aria-pressed", b === btn));
          action(btn, i);
        }),
    );
  }
  group("speeds", (btn) => (speed = Number(btn.dataset.speed)));
  group("views", (_, i) => {
    viewMode = ["count", "share", "traits"][i];
    chart();
  });
  function expand() {
    tab(false);
    const big = document.body.classList.toggle("expanded");
    drawScene();
    $("expand").innerHTML = icon(big ? "shrink" : "expand");
    $("expand").title = big ? "Exit expanded view" : "Expand island";
    $("expand").setAttribute("aria-label", $("expand").title);
  }
  $("expand").onclick = expand;
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && document.body.classList.contains("expanded")) return expand();
    if (e.metaKey || e.ctrlKey || e.altKey || document.querySelector("dialog[open]")) return;
    const active = document.activeElement;
    if (active?.matches("input, select, textarea, #graph")) return;
    if (e.key === " ") {
      if (active?.matches("summary, a, [role='button']")) return;
      if (active?.tagName === "BUTTON") active.blur();
      e.preventDefault();
      if (!$("play").disabled) $("play").click();
    } else if (e.key === "ArrowRight" || e.key === ".") {
      e.preventDefault();
      if (!$("step").disabled) $("step").click();
    } else if (e.key === "r" || e.key === "R") {
      e.preventDefault();
      $("replay").click();
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
  function position(tip, x, y) {
    tip.hidden = false;
    tip.style.left = Math.max(0, Math.min(x + 10, tip.parentNode.clientWidth - tip.offsetWidth)) + "px";
    tip.style.top = Math.max(0, Math.min(y + 10, tip.parentNode.clientHeight - tip.offsetHeight)) + "px";
  }
  $("meadow").onpointermove = $("meadow").onpointerdown = (e) => {
    const tip = $("birdTip"),
      b = meadow.inspect(e.offsetX, e.offsetY);
    if (!b || playing || (e.buttons && e.type === "pointermove")) {
      tip.hidden = true;
      return;
    }
    tip.innerHTML = `<strong>${b.type} #${b.id}</strong><br>Energy ${b.energy.toFixed(2)}<br>Size ${b.size.toFixed(2)} · Speed ${b.speed.toFixed(2)}`;
    position(tip, e.offsetX, e.offsetY);
  };
  $("meadow").onpointerleave = (e) => {
    if (e.pointerType !== "touch") $("birdTip").hidden = true;
  };

  const graph = $("graph"),
    pad = 36,
    right = 18;
  function chart() {
    const legend = $("traitLegend");
    if (viewMode === "traits") {
      legend.hidden = false;
      let html = `<span><i style="background:${traitColors.size}"></i>Size</span><span><i style="background:${traitColors.speed}"></i>Speed</span>`;
      if (focusStrategy) {
        const fc = colors[types.indexOf(focusStrategy)];
        html += `<span><i style="background:${fc}"></i>${focusStrategy} size</span><span><i class="dash" style="border-color:${fc}"></i>${focusStrategy} speed</span>`;
      }
      legend.innerHTML = html;
    } else {
      legend.hidden = true;
      legend.innerHTML = "";
    }
    const w = graph.clientWidth,
      h = graph.clientHeight,
      dpr = window.devicePixelRatio || 1;
    if (!w || !h) return;
    graph.width = w * dpr;
    graph.height = h * dpr;
    const c = graph.getContext("2d");
    c.scale(dpr, dpr);
    const rows = history.slice(-201),
      traitRows = traitHistory.slice(-201),
      first = rows[0].day;
    const span = Math.max(1, rows.length - 1);
    const isTraits = viewMode === "traits",
      isShare = viewMode === "share";
    const peak = Math.max(1, ...rows.flatMap((row) => Object.values(row.counts)));
    const step = isShare ? 25 : Math.ceil(peak / 4);
    const X = (d) => pad + ((w - pad - right) * (d - first)) / span;
    const Y = (n) => (isTraits ? h - 25 - ((h - 35) * (n - 0.5)) / 1.5 : h - 25 - ((h - 35) * n) / (4 * step));
    const value = (row, t) =>
      isShare ? (row.total ? (100 * row.counts[t]) / row.total : 0) : row.counts[t];
    function line(x1, y1, x2, y2, color) {
      c.strokeStyle = color;
      c.beginPath();
      c.moveTo(x1, y1);
      c.lineTo(x2, y2);
      c.stroke();
    }
    function drawSeries(pts, { color, width = 2, alpha = 1, dash = [] }) {
      c.save();
      c.globalAlpha = alpha;
      c.strokeStyle = c.fillStyle = color;
      c.lineWidth = width;
      c.setLineDash(dash);
      c.beginPath();
      let drawing = false,
        lastPt = null;
      for (const [px, py] of pts) {
        if (py == null) {
          drawing = false;
          continue;
        }
        if (drawing) c.lineTo(px, py);
        else {
          c.moveTo(px, py);
          drawing = true;
        }
        lastPt = [px, py];
      }
      c.stroke();
      c.setLineDash([]);
      if (lastPt) {
        c.beginPath();
        c.arc(lastPt[0], lastPt[1], width > 2.4 ? 4 : 3.4, 0, Math.PI * 2);
        c.fill();
      }
      c.restore();
    }
    c.font = "11px -apple-system, system-ui, sans-serif";
    c.fillStyle = "#abc0c0";
    c.textAlign = "right";
    if (isTraits) {
      for (const v of [0.5, 1.0, 1.5, 2.0]) {
        const y = Y(v);
        line(pad, y, w - right, y, "#ffffff1c");
        c.fillText(v.toFixed(1), pad - 8, y + 4);
      }
    } else {
      for (let i = 0; i <= 4; i++) {
        const n = i * step,
          y = Y(n);
        line(pad, y, w - right, y, "#ffffff1c");
        c.fillText(n + (isShare ? "%" : ""), pad - 8, y + 4);
      }
    }
    c.textAlign = "center";
    const ticks = Math.min(rows.length - 1, w < 480 ? 4 : 5);
    for (let i = 0; i <= ticks; i++) {
      const d = first + Math.round((i * span) / (ticks || 1));
      c.fillText((i === 0 ? "Day " : "") + d, X(d), h - 4);
    }
    c.lineJoin = "round";
    c.lineCap = "round";
    if (isTraits) {
      const baseAlpha = focusStrategy ? 0.45 : 1;
      const baseWidth = focusStrategy ? 1.6 : 2.2;
      drawSeries(
        traitRows.map((r) => [X(r.day), r.meanSize == null ? null : Y(r.meanSize)]),
        { color: traitColors.size, width: baseWidth, alpha: baseAlpha },
      );
      drawSeries(
        traitRows.map((r) => [X(r.day), r.meanSpeed == null ? null : Y(r.meanSpeed)]),
        { color: traitColors.speed, width: baseWidth, alpha: baseAlpha },
      );
      if (focusStrategy) {
        const fc = colors[types.indexOf(focusStrategy)];
        drawSeries(
          traitRows.map((r) => [
            X(r.day),
            r.byType[focusStrategy] == null ? null : Y(r.byType[focusStrategy].meanSize),
          ]),
          { color: fc, width: 2.8 },
        );
        drawSeries(
          traitRows.map((r) => [
            X(r.day),
            r.byType[focusStrategy] == null ? null : Y(r.byType[focusStrategy].meanSpeed),
          ]),
          { color: fc, width: 2.8, dash: [5, 3] },
        );
      }
    } else {
      const order = types
        .map((t, i) => ({ t, i }))
        .sort((a, b) => Number(a.t === focusStrategy) - Number(b.t === focusStrategy));
      for (const { t, i } of order) {
        const focused = focusStrategy === t,
          dim = focusStrategy && !focused;
        c.save();
        c.globalAlpha = dim ? 0.22 : 1;
        c.lineWidth = focused ? 3.2 : 2;
        c.strokeStyle = c.fillStyle = colors[i];
        c.beginPath();
        for (const row of rows) c.lineTo(X(row.day), Y(value(row, t)));
        c.stroke();
        const last = rows.at(-1);
        c.beginPath();
        c.arc(X(last.day), Y(value(last, t)), focused ? 4.2 : 3.6, 0, Math.PI * 2);
        c.fill();
        c.restore();
      }
    }
    const row = history[hoverDay],
      traitRow = traitHistory[hoverDay],
      tip = $("chartTip");
    if (!row || hoverDay < first) {
      tip.hidden = true;
      tip.innerHTML = "";
      return;
    }
    const x = X(hoverDay);
    c.lineWidth = 1;
    line(x, 7, x, Y(isTraits ? 0.5 : 0), "#657b70");
    if (isTraits) {
      const fmt = (v) => (v == null ? "–" : v.toFixed(2));
      let tipHtml =
        `<strong>Day ${hoverDay}</strong>` +
        `<div><i style="background:${traitColors.size}"></i>Size<b>${fmt(traitRow?.meanSize)}</b></div>` +
        `<div><i style="background:${traitColors.speed}"></i>Speed<b>${fmt(traitRow?.meanSpeed)}</b></div>`;
      if (focusStrategy) {
        const fc = colors[types.indexOf(focusStrategy)];
        const ft = traitRow?.byType[focusStrategy];
        tipHtml +=
          `<div><i style="background:${fc}"></i>${focusStrategy} size<b>${fmt(ft?.meanSize)}</b></div>` +
          `<div><i style="background:${fc};opacity:0.65"></i>${focusStrategy} speed<b>${fmt(ft?.meanSpeed)}</b></div>`;
      }
      tip.innerHTML = tipHtml;
    } else {
      tip.innerHTML =
        "<strong>Day " +
        hoverDay +
        "</strong>" +
        types
          .map(
            (t, i) =>
              `<div><i style="background:${colors[i]}"></i>${t}<b>${isShare ? value(row, t).toFixed(1) + "%" : row.counts[t]}</b></div>`,
          )
          .join("");
    }
    position(tip, x, 0);
  }
  graph.onpointermove = graph.onpointerdown = (e) => {
    const last = history.length - 1,
      span = Math.min(last, 200);
    const f = Math.min(1, Math.max(0, (e.offsetX - pad) / (graph.clientWidth - pad - right)));
    hoverDay = last - span + Math.round(f * span);
    chart();
  };
  graph.onkeydown = (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    const last = history.length - 1;
    hoverDay = Math.max(
      0,
      last - 200,
      Math.min(last, (hoverDay ?? last) + (e.key === "ArrowLeft" ? -1 : 1)),
    );
    chart();
  };
  graph.onblur = graph.onpointerleave = () => {
    hoverDay = null;
    chart();
  };
  $("download").onclick = () => {
    const cfg = world.config;
    const keys = [
      "seed",
      "population",
      "resources",
      "value",
      "cost",
      "mix",
      "enabled",
      "mutation",
      "capacity",
      "days",
      "threshold",
      "sizeNoise",
      "speedNoise",
      "sizeCost",
      "speedCost",
    ];
    const csv = [
      ["day", "total", ...types, ...keys].join(","),
      ...history.map((row) =>
        [
          row.day,
          row.total,
          ...Object.values(row.counts),
          ...keys.map((k) => (k === "enabled" ? cfg[k].join("|") : cfg[k])),
        ].join(","),
      ),
    ].join("\r\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "flock-" + cfg.seed + "-day-" + world.day + ".csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const hasQuery = Boolean(location.search && location.search !== "?");
  const initialConfig = hasQuery
    ? Flock.configFromQuery(location.search, demo, { clampToUi: true })
    : demo;
  start(initialConfig, hasQuery ? 0 : 20);
  new ResizeObserver(drawScene).observe($("meadow"));
  new ResizeObserver(chart).observe(graph);
})();
