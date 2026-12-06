// Scenarios page: one click runs scenario tokens through the stock-and-flow
// engine (POST /api/scenarios/run) and shows each output in 2075 against
// business as usual under a steady climate. Explanations live in hover
// tooltips so the page itself stays uncluttered.

const DECIMALS = {
  groundwater: 1,
  surface_water: 0,
  ndvi: 3,
  wildfire: 3,
  wildlife: 3,
  grace: 3,
};
// Short unit labels for the cards; the full unit is in each card's tooltip.
const UNITS = {
  groundwater: "ft deep",
  surface_water: "cfs",
  ndvi: "",
  wildfire: "",
  wildlife: "",
  grace: "cm",
};
const GROUP_LABELS = { "Population growth": "Population", "Economic growth": "Economy" };

const buttonsEl = document.getElementById("scenario-buttons");
const readoutsEl = document.getElementById("readouts");
const statusEl = document.getElementById("status");
const climateEl = document.getElementById("climate");
const legendEl = document.getElementById("legend");

const ENSEMBLE_N = 20;
const SVG_NS = "http://www.w3.org/2000/svg";
const W = 240, H = 72, PAD = 4;

const active = new Map();  // scenario type -> selected scenario (at most one each)
const buttons = new Map(); // scenario code -> its button
let runId = 0;             // newest request wins

function fmt(key, x) {
  return x.toFixed(DECIMALS[key] ?? 2);
}

function signed(key, x) {
  const s = fmt(key, Math.abs(x));
  if (Number(s) === 0) return fmt(key, 0);
  return (x > 0 ? "+" : "−") + s;
}

function showStatus(text) {
  statusEl.textContent = text;
  statusEl.hidden = !text;
}

// 50-year lines for the scenario and business as usual, with the 10th–90th
// percentile band across the climate ensemble around the scenario. The server
// decides each year's colour (scenarios.py): green where the scenario is
// better than business as usual, red where worse, neutral where the two are
// indistinguishable or the gain is only treated wastewater.
function sparkline(out, years) {
  const series = [out.scenario, out.bau, out.band_low ?? [], out.band_high ?? []].flat();
  let lo = Math.min(...series), hi = Math.max(...series);
  if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
  const x = (i) => PAD + (i / (years.length - 1)) * (W - 2 * PAD);
  const y = (v) => H - PAD - ((v - lo) / (hi - lo)) * (H - 2 * PAD);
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
    let tip = `${last}, ${out.unit}. Business as usual: ${fmt(key, out.final.bau)}.`;
    card.title = tip;
    if (out.note) {
      const note = document.createElement("p");
      note.className = "note";
      note.textContent = out.note;
      card.append(note);
    }
    card.append(sparkline(out, result.years));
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
        ensemble_n: ENSEMBLE_N,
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
init();
