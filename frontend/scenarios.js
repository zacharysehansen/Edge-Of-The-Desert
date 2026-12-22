// Scenarios page: one click runs scenario tokens through the engine
// (POST /api/scenarios/run) and shows each output in 2100 against business as
// usual under the same climate run. Explanations live in hover tooltips so the
// page itself stays uncluttered.

const DECIMALS = {
  urban_groundwater: 0,
  recharge_groundwater: 0,
  greenness: 1,
  river: 0,
  fish: 1,
  birds: 1,
  wildfire: 0,
  mammals: 1,
};
// Short unit labels for the cards; the full unit is in each card's tooltip.
const UNITS = {
  urban_groundwater: "ft deep",
  recharge_groundwater: "ft deep",
  greenness: "index",
  river: "acre feet a year",
  fish: "miles all year",
  birds: "index",
  wildfire: "risk",
  mammals: "index",
};
const FIRE_CLASS = ["", "Low", "Medium", "High"];
const GROUP_LABELS = { "Population growth": "Population", "Economic growth": "Economy" };

const buttonsEl = document.getElementById("scenario-buttons");
const readoutsEl = document.getElementById("readouts");
const statusEl = document.getElementById("status");
const climateEl = document.getElementById("climate");
const legendEl = document.getElementById("legend");
const droughtEl = document.getElementById("drought");

const SVG_NS = "http://www.w3.org/2000/svg";
const W = 240, H = 72, PAD = 4;

const active = new Map();  // scenario type -> selected scenario (at most one each)
const buttons = new Map(); // scenario code -> its button
let runId = 0;             // newest request wins

function fmt(key, x) {
  if (key === "wildfire" && x >= 1) return FIRE_CLASS[Math.round(x)];
  if (key === "river") return Math.round(x).toLocaleString("en-US");
  return x.toFixed(DECIMALS[key] ?? 2);
}

function signed(key, x) {
  if (key === "wildfire") return x === 0 ? "0" : `${x > 0 ? "+" : "−"}${Math.abs(x)} class`;
  const s = fmt(key, Math.abs(x));
  if (Number(s.replace(/,/g, "")) === 0) return fmt(key, 0);
  return (x > 0 ? "+" : "−") + s;
}

function showStatus(text) {
  statusEl.textContent = text;
  statusEl.hidden = !text;
}

// Lines from 2026 to 2100: the ensemble median for the scenario and business as
// usual, with the scenario's 10th to 90th percentile band (engine/ensemble.py). The server decides
// each year's colour (engine/groundwater.py): green where the scenario is
// better than business as usual, red where worse, neutral within the output's
// no change band (one foot, one greenness index point, 500 acre feet).
function sparkline(out, years) {
  const series = [out.scenario, out.bau, out.band_low ?? [], out.band_high ?? []].flat();
  let lo = Math.min(...series), hi = Math.max(...series);
  if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
  const x = (i) => PAD + (i / (years.length - 1)) * (W - 2 * PAD);
  // depth below land surface: a shallower water table is drawn higher
  const up = out.better === "lower" ? -1 : 1;
  const y = (v) => H / 2 - up * ((v - (lo + hi) / 2) / (hi - lo)) * (H - 2 * PAD);
  const path = (arr) => arr.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");

  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("class", "spark");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `${out.label} from ${years[0]} to ${years[years.length - 1]}`);
  const add = (cls, d) => {
    const el = document.createElementNS(SVG_NS, "path");
    el.setAttribute("class", cls);
    el.setAttribute("d", d);
    el.setAttribute("vector-effect", "non-scaling-stroke");
    svg.append(el);
  };
  if (out.band_low && out.band_high) {
    const upper = path(out.band_high);
    const lower = [...out.band_low].reverse()
      .map((v, j) => `L${x(out.band_low.length - 1 - j).toFixed(1)},${y(v).toFixed(1)}`).join("");
    add("band", upper + lower + "Z");
  }
  add("bau", path(out.bau));
  // Segment i joins year i-1 to year i and takes year i's colour; runs of
  // same-coloured segments become one path, so the line stays continuous.
  const pt = (i) => `${x(i).toFixed(1)},${y(out.scenario[i]).toFixed(1)}`;
  const states = out.verdicts;
  let d = `M${pt(0)}`;
  for (let i = 1; i < out.scenario.length; i++) {
    d += `L${pt(i)}`;
    if (i === out.scenario.length - 1 || states[i + 1] !== states[i]) {
      add(`scen ${states[i]}`, d);
      d = `M${pt(i)}`;
    }
  }
  return svg;
}

function renderReadouts(result) {
  readoutsEl.replaceChildren();
  const last = result.years[result.years.length - 1];
  for (const [key, out] of Object.entries(result.outputs)) {
    const card = document.createElement("article");
    card.className = "readout";
    card.innerHTML = `<h3></h3><div class="line"><span class="value"></span><span class="unit"></span><span class="diff"></span></div>`;
    card.querySelector("h3").textContent = out.label;
    card.querySelector(".value").textContent = fmt(key, out.final.scenario);
    card.querySelector(".unit").textContent = UNITS[key] ?? out.unit;
    const diffEl = card.querySelector(".diff");
    diffEl.textContent = signed(key, out.final.diff);
    diffEl.classList.add(out.final.verdict);
    // three levels (engine/groundwater.py _verdict): a small change still shows its direction
    if (out.final.verdict.endsWith("-small")) diffEl.title = "A small change: under the amount the page calls clear.";
    const nm = out.not_modeled;
    if (nm && nm.only) {
      // no pathway in the model: a zero here would wrongly read as "no effect"
      diffEl.textContent = "not modeled";
      diffEl.className = "diff not-modeled";
    }
    let tip = `${last}, ${out.unit}. Business as usual: ${fmt(key, out.final.bau)}.`;
    card.title = tip;
    if (out.range) {
      // wildfire follows the weather, not the scenario: show its mildest and worst years (engine/groundwater.py)
      const r = out.range;
      card.querySelector(".value").textContent = `${r.mildest.toFixed(1)} to ${r.worst.toFixed(1)}`;
      card.querySelector(".unit").textContent = "fires a year";
      diffEl.textContent = "";
      card.title = "Mildest and worst years to 2100 over five climate runs: expected fires of 10 acres or more.";
      const p = document.createElement("p");
      p.className = "wells";
      p.textContent = `Mildest to worst year, set by the weather. Average ${r.mean.toFixed(1)}; ` +
        `high risk in ${Math.round(100 * r.high_share)}% of years. Not modeled: the scenarios' land changes ` +
        `do not reach the fire model. Uncertain: rain moves fires, but how much is not well tested.`;
      card.append(p);
      if (out.large) {
        // second view: large fires in the ranges around Tucson, driven by heat (engine/fire.py large)
        const L = out.large;
        const q = document.createElement("p");
        q.className = "wells";
        q.textContent = `Large fires around Tucson (1,000+ acres): about ${L.mean_2026_2035.toFixed(1)} a year ` +
          `now, ${L.mean_2071_2100.toFixed(1)} by 2071 to 2100 (${L.observed_1984_2010.toFixed(1)} in 1984 to 2010). ` +
          `Heat drives these; the near-home fires above follow winter rain.`;
        q.title = L.note;
        card.append(q);
      }
    }
    if (out.built_land !== undefined && out.built_land !== null) {
      // plant cover on the land the scenario builds on, against the desert it replaced (engine/greenness.py)
      const p = document.createElement("p");
      p.className = "wells";
      const v = out.built_land;
      p.textContent = `Where it builds: plant cover ${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)} points ` +
        `of ground (Tucson's desert is 16.7% covered)`;
      card.append(p);
    }
    if (out.wells) {
      // registered wells whose reported depth the water table reaches (engine/wells.py)
      const w = out.wells;
      const pct = (v) => `${Math.round(100 * v)}%`;
      const last = w.scenario_share.length - 1;
      const p = document.createElement("p");
      p.className = "wells";
      const past = w.first_past.scenario ? `, past ${pct(w.threshold)} in ${w.first_past.scenario}` : "";
      p.textContent = `Wells at risk in 2100: ${pct(w.scenario_share[last])} of ${w.counted.toLocaleString()} ` +
        `(business as usual ${pct(w.bau_share[last])})${past}`;
      p.title = "Registered pumping wells whose reported depth the projected water table reaches, " +
        "from ADWR's well registry. Depths are reported by owners and drillers and are not checked.";
      card.append(p);
    }
    if (out.unmet) {
      // demand the pumping cap leaves unsupplied (engine/groundwater.py _unmet): the cost of the shallower water
      const u = out.unmet;
      const af = (v) => Math.round(v / 1000).toLocaleString() + ",000";
      const p = document.createElement("p");
      p.className = "unmet";
      p.textContent = `Demand not supplied in 2100: ${af(u.final)} acre feet a year, ` +
        `${Math.round(100 * u.final_share)}% of demand (most ${af(u.peak)} in ${u.peak_year})`;
      p.title = u.note;
      card.append(p);
    }
    if (nm) {
      const p = document.createElement("p");
      p.className = "wells not-modeled";
      p.textContent = nm.only ? nm.note : `${nm.codes.join(", ")}: ${nm.note.replace(/^Not modeled: /, "not modeled, ")}`;
      card.append(p);
    }
    const head = result.headlines?.outputs?.[key];
    if (head && !head.not_modeled) {
      // ensemble headlines (engine/ensemble.py): same climate runs, so only the policy differs
      const p = document.createElement("p");
      p.className = "headline";
      const harm = head.futures_harmed ? `, hurts in ${head.futures_harmed}` : "";
      p.textContent = `Helps in ${head.futures_helped} of ${head.futures} futures${harm} ` +
        `(${head.runs_helped} of ${head.runs} in this climate).`;
      p.title = "Counted on 2071 to 2100 against business as usual under the same climate run, so only the " +
        "policy differs. Against today's climate held steady, which includes what the climate future does: " +
        `${signed(key, head.against_steady.change)}.`;
      card.append(p);
    }
    if (out.note) {
      const note = document.createElement("p");
      note.className = "note";
      note.textContent = out.note;
      card.append(note);
    }
    card.append(sparkline(out, result.years));
    readoutsEl.append(card);
  }
  const until = result.headlines?.until;
  if (until) {
    // years until a threshold is crossed, on the ensemble median (engine/ensemble.py THRESHOLDS)
    const names = {
      city_wells_10pct: "Wells at risk under the city pass 10%",
      recharge_wells_10pct: "Wells at risk in the recharge zone pass 10%",
      fish_half: "Native fish habitat falls to half",
      wildfire_high: "Wildfire risk reaches high",
      greenness_90: "Greenness falls below 90",
      birds_90: "Birds fall below 90",
      mammals_90: "Desert mammals fall below 90",
    };
    const card = document.createElement("article");
    card.className = "readout until";
    const h = document.createElement("h3");
    h.textContent = "Years until";
    card.append(h);
    for (const [k, label] of Object.entries(names)) {
      const u = until[k], b = result.headlines.until_bau[k];
      const p = document.createElement("p");
      p.className = "wells";
      const yr = (v) => (v.first_year ? String(v.first_year) : "not by 2100");
      p.textContent = `${label}: ${yr(u)} (business as usual ${yr(b)})`;
      p.title = `${Math.round(100 * u.members_crossing)}% of ensemble members cross it by 2100.`;
      card.append(p);
    }
    readoutsEl.append(card);
  }
  legendEl.hidden = false;
}

async function run() {
  const chosen = [...active.values()];
  if (chosen.length === 0) {
    runId++;
    readoutsEl.replaceChildren();
    legendEl.hidden = true;
    showStatus("");
    return;
  }
  const id = ++runId;
  try {
    const resp = await fetch("/api/scenarios/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        codes: chosen.map((s) => s.code),
        climate_future: climateEl.value,
        megadrought: droughtEl.checked,
      }),
    });
    const result = await resp.json();
    if (!resp.ok) throw new Error(result.error || resp.statusText);
    if (id !== runId) return; // a later click won
    showStatus("");
    renderReadouts(result);
  } catch (err) {
    if (id === runId) showStatus(`The run failed: ${err.message}`);
  }
}

// One scenario per type can be active; clicking the active one turns it off.
function toggle(scenario) {
  const current = active.get(scenario.type);
  if (current?.code === scenario.code) active.delete(scenario.type);
  else active.set(scenario.type, scenario);
  const selected = new Set([...active.values()].map((s) => s.code));
  for (const [code, b] of buttons) b.setAttribute("aria-pressed", String(selected.has(code)));
  run();
}

async function init() {
  try {
    const resp = await fetch("/api/scenarios");
    const { scenarios } = await resp.json();
    const groups = new Map();
    for (const s of scenarios) {
      if (!groups.has(s.type)) {
        const group = document.createElement("div");
        group.className = "group";
        const h = document.createElement("h2");
        h.textContent = GROUP_LABELS[s.type] ?? s.type;
        const row = document.createElement("div");
        row.className = "buttons";
        group.append(h, row);
        buttonsEl.append(group);
        groups.set(s.type, row);
      }
      const b = document.createElement("button");
      b.className = "scenario";
      b.type = "button";
      b.title = s.description;
      b.setAttribute("aria-pressed", "false");
      b.innerHTML = `<span class="code"></span> <span class="title"></span>`;
      b.setAttribute("aria-label", `${s.code} ${s.title}`);
      b.querySelector(".code").textContent = s.code;
      b.querySelector(".title").textContent = s.title;
      b.addEventListener("click", () => toggle(s));
      buttons.set(s.code, b);
      groups.get(s.type).append(b);
    }
  } catch (err) {
    showStatus(`Could not reach the engine server: ${err.message}`);
  }
}

climateEl.addEventListener("change", run);
droughtEl.addEventListener("change", run);
init();
