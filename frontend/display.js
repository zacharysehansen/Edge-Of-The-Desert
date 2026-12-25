// The page shows today until something is pressed. Each press asks the server for one combination (models/lookup.py), and
// every number on the page comes from that answer.

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const FIRST_RIVER = "72"; // the river future used when something else is pressed first
const GROUPS = [
  ["river", "River after 2028", "--climate"], ["population", "Growth", "--human"], ["economy", "Business", "--human"],
  ["policy", "Water policy", "--human"], ["extra", "Climate and wells", "--climate"],
];
const UNPRESSED = { population: "today", economy: "none", policy: "none", climate: "today", wells: "today" };
const SOURCES = [
  ["river", "Colorado River water", (w, e, i) => w.river_used[e][i]],
  ["stored", "Water taken from storage", (w, e, i) => w.from_storage[e][i]],
  ["ground", "Groundwater", (w, e, i) => w.groundwater[e][i]],
  ["missing", "Shortage: nothing supplies it", (w, e, i) => w.shortage[e][i]],
];
// Name, unit of the change, and whether more of it is better (1) or worse (-1)
const CARDS = [
  ["shortage", "Shortage", "acre feet a year", -1], ["stored", "Water in storage", "acre feet", 1],
  ["avra_groundwater", "Water table under Avra Valley", "feet", 1], ["groundwater", "Water table under the city", "feet", 1],
  ["over_limit", "Pumped past the legal limit", "acre feet a year", -1], ["river_water", "River flow", "acre feet a year", 1],
  ["greenness", "Greenness", "percent", 1], ["desert_birds", "Desert birds", "percent", 1],
  ["wildfire", "Fires near town", "percent", -1], ["large_fires", "Large mountain fires", "percent", -1],
];
const WHOLE = { greenness: "Whole town", desert_birds: "Whole town" };
const PLACE_RESULTS = { greenness: ["greenness"], desert_birds: ["desert_birds", "river_birds"], river_water: ["river_water"] };
const EVIDENCE = {
  strong: "Strong evidence", likely: "Likely", "too small to matter": "Tested, and too small to matter",
  "adds up water": "Adds up water", "direction only": "No number: only a direction is known",
};

const state = { choices: null, today: null, chosen: {}, cell: null, same: null, year: 2100, asked: 0, timer: null };

// Words and numbers

const count = (v) => Math.round(Math.abs(v) < 100 ? v : Math.abs(v) < 10000 ? Math.round(v / 100) * 100 : Math.round(v / 1000) * 1000)
  .toLocaleString("en-US");
const amount = (v, unit) => (unit.startsWith("acre") ? count(v) : Math.round(v).toLocaleString("en-US"));
const signed = (v, unit) => { const s = amount(Math.abs(v), unit); return s === "0" ? "0" : (v > 0 ? "+" : "−") + s; };
const unitOf = (unit) => (unit === "percent" ? "%" : ` ${unit}`);

function make(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

function draw(tag, attributes, parent) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  parent.append(node);
  return node;
}

// The choices

function buttons() {
  $("controls").replaceChildren(...GROUPS.map(([group, title, hue]) => {
    const list = group === "extra"
      ? [["climate", "wetter"], ["climate", "dry"], ["wells", "valley"]]
      : Object.keys(state.choices[group]).filter((code) => code !== UNPRESSED[group]).map((code) => [group, code]);
    const row = make("div", { class: "buttons", style: `--n:${list.length}` }, ...list.map(([setting, code]) => {
      const button = make("button", { type: "button", class: "choice", "aria-pressed": "false", "data-setting": setting, "data-code": code });
      const name = state.choices[setting][code];
      if (/^[PEW]-/.test(code)) button.append(make("b", {}, `${code} `), name);
      else if (setting === "river") button.append(make("b", {}, name.split(":")[0]), make("br"), `${Number(code)},000 acre feet a year`);
      else button.append(setting === "climate" ? `${name} climate` : name);
      button.addEventListener("click", () => press(setting, code));
      return button;
    }));
    return make("section", { class: "group", style: `--hue:var(${hue})` }, make("h2", {}, title), row);
  }));
}

function press(setting, code) {
  const next = { ...state.chosen };
  let note = "";
  if (next[setting] === code) {
    delete next[setting];
    if (setting === "river" && Object.keys(next).length) {
      next.river = code;
      note = "Pick another river future, or clear the other choices first.";
    } else if (Object.keys(next).join() === "river" && state.filled) delete next.river;
  } else next[setting] = code;
  if (setting === "river") state.filled = false;
  if (Object.keys(next).length && !next.river) {
    next.river = FIRST_RIVER;
    state.filled = true;
    note = "River water is set to the large cut. Pick another future in the first row.";
  }
  choose(next, note);
}

async function choose(chosen, note = "") {
  const ask = ++state.asked;
  if (!Object.keys(chosen).length) {
    stop();
    Object.assign(state, { chosen, cell: null, same: null, filled: false });
    say("");
    return render();
  }
  $("charts").classList.add("loading");
  $("cards").classList.add("loading");
  try {
    // The same river and climate with today's town, so the page can say what the town's own choices add
    const outside = { river: chosen.river, ...(chosen.climate && { climate: chosen.climate }) };
    const alone = Object.keys(chosen).length === Object.keys(outside).length;
    const [cell, same] = await Promise.all([get("cell", chosen), alone ? null : get("cell", outside)]);
    if (ask !== state.asked) return; // a later press has taken over
    Object.assign(state, { chosen, cell, same });
    say(note);
    render();
  } catch (error) {
    if (ask === state.asked) say(`Could not get that combination: ${error.message}`, true);
  } finally {
    if (ask === state.asked) for (const id of ["charts", "cards"]) $(id).classList.remove("loading");
  }
}

async function get(name, asked = {}) {
  const answer = await fetch(`/api/${name}?${new URLSearchParams(asked)}`);
  const found = await answer.json();
  if (!answer.ok) throw new Error(found.error);
  return found;
}

function say(text, bad = false) {
  $("message").textContent = text || (state.cell || bad ? "" : "This is how things are now. Press any button to see what it changes.");
  $("message").classList.toggle("error", bad);
}

// The page

function render() {
  const { cell, chosen } = state;
  for (const button of document.querySelectorAll(".choice")) {
    button.setAttribute("aria-pressed", String(chosen[button.dataset.setting] === button.dataset.code));
  }
  for (const id of ["reset", "time", "charts", "table-box"]) $(id).hidden = !cell;
  if (!cell) say("");
  $("where").textContent = cell ? title(cell) : "Today";
  if (cell) { charts(); table(); }
  atYear();
}

function title(cell) {
  const parts = [cell.names.river.split(":")[0]];
  for (const group of ["population", "economy", "policy", "climate", "wells"]) {
    if (cell.chosen[group] !== UNPRESSED[group]) {
      parts.push(cell.names[group] + (group === "climate" ? " climate" : ""));
    }
  }
  return parts.join(" + ");
}

/** Everything that follows the year. */
function atYear() {
  const { cell, today, year } = state;
  $("year").value = year;
  $("year-now").textContent = year;
  const i = cell ? year - cell.years[0] : 0;
  const parts = SOURCES.map(([key, name, read]) => ({
    key, name, value: cell ? read(cell.water, "middle", i) : { river: today.river_used.value, ground: today.groundwater.value }[key] ?? 0,
  }));
  const need = cell ? cell.water.needed.middle[i] : today.needed.value;
  const short = parts[3].value;
  const river = Math.round((100 * parts[0].value) / need);
  $("headline").textContent = !cell
    ? `Today ${count(today.people.value)} people need ${count(need)} acre feet of water a year. ${river}% of it is Colorado River water, and nothing is short.`
    : `In ${year} the town needs ${count(need)} acre feet a year. ` + (short >= 1000
      ? `${count(short)} of it, or ${Math.round((100 * short) / need)}%, has no source.`
      : `All of it has a source, and ${river}% is Colorado River water.`);
  $("bar").replaceChildren(...parts.filter((p) => p.value > 0).map((p) => {
    const share = p.value / need;
    const block = make("div", { class: p.key, style: `flex:${p.value} 1 0` }, share * $("bar").clientWidth > 64 && p.key !== "missing" ? count(p.value) : "");
    hover(block, () => [p.name, [[null, `${count(p.value)} acre feet a year`, `${Math.round(100 * share)}%`]]]);
    return block;
  }));
  $("bar").setAttribute("aria-label", parts.map((p) => `${p.name}: ${count(p.value)}`).join(", "));
  $("legend").replaceChildren(...parts.filter((p) => cell || p.value > 0).map((p) =>
    make("li", {}, make("i", { class: p.key }), `${p.name}${p.value > 0 && (p.value / need) * $("bar").clientWidth <= 64 || p.key === "missing" ? ` (${count(p.value)})` : ""}`)));
  const still = cell ? CARDS.filter(([name]) => name !== "shortage" && cell.results[name][i].label === "not connected") : [];
  $("cards").replaceChildren(...(cell ? CARDS.filter((c) => !still.includes(c)).map((c) => card(...c, i)) : factCards()));
  $("still").textContent = still.length ? `Not affected: ${still.map(([, heading]) => heading.toLowerCase().replace("avra valley", "Avra Valley")).join(", ")}.` : "";
  for (const line of document.querySelectorAll(".now")) {
    const x = line.parentNode.scaleX(i);
    line.setAttribute("x1", x);
    line.setAttribute("x2", x);
  }
}

function factCards() {
  const t = state.today;
  const fact = (name, value, unit, text, source) => make("article", { class: "card" }, make("h3", {}, name),
    make("p", { class: "value" }, value, make("small", {}, ` ${unit}`)), make("p", { class: "more" }, text),
    make("details", {}, make("summary", {}, "Where this comes from"), source));
  return [
    fact("Colorado River water it can take", count(t.river.value), "acre feet a year", "The town drinks part of it and stores the rest underground.", t.river.source),
    fact("Water in storage", count(t.stored.value), "acre feet", "River water saved under Avra Valley, west of the city.", t.stored.source),
    fact("Shortage", "None", "", "Every home and business gets its water.", t.shortage.source),
    fact("Water table under Avra Valley", amount(t.avra_depth.value, "feet"), "feet down", "The water is this far under the ground.", t.avra_depth.source),
    fact("Groundwater the city pumps", count(t.groundwater.value), "acre feet a year", "A small part of what the town uses.", t.groundwater.source),
    fact("River flow", count(t.river_water.value), "acre feet a year", "Treated wastewater and storm water in the Santa Cruz.", t.river_water.source),
    fact("Greenness", t.greenness.value.toFixed(2), "from 0 to 1", "How green the town looks from space in summer.", t.greenness.source),
    fact("Fires near town", t.wildfire.value.toFixed(1), "a year", "Fires of 10 acres or more.", t.wildfire.source),
    fact("Large mountain fires", t.large_fires.value.toFixed(1), "a year", "Fires of 1,000 acres or more within 100 km.", t.large_fires.source),
  ];
}

/** The label in words, and whether it is good news. */
function verdict(row, good) {
  const way = row.label.endsWith("up") ? 1 : row.label.endsWith("down") ? -1 : 0;
  const words = { up: "▲ Up", down: "▼ Down", "leans up": "▲ Leans up", "leans down": "▼ Leans down", "little change": "Little change",
    "not connected": "Not affected" };
  return [words[row.label], way === 0 ? "same" : way === good ? "better" : "worse"];
}

function card(name, heading, unit, good, i) {
  const row = state.cell.results[name][i];
  const [word, news] = verdict(row, good);
  const none = row.middle === null;
  const box = make("article", { class: "card" }, make("h3", {}, heading));
  if (!none) {
    box.append(make("p", { class: "value" }, signed(row.middle, unit), make("small", {}, unitOf(unit))));
  }
  if (name === "shortage" && (row.label === "not connected" || row.label === "little change")) {
    box.append(make("p", { class: "value" }, state.cell.water.shortage.middle[i] < 1 ? "None" : "Very small"));
  } else box.append(make("p", { class: `word ${news}` }, word));
  if (!none) {
    const [low, high] = [signed(row.low, unit), signed(row.high, unit)];
    const text = [WHOLE[name] && `${WHOLE[name]}.`, low !== high && `Could be ${low} to ${high}.`].filter(Boolean).join(" ");
    if (text) box.append(make("p", { class: "more" }, text));
  }
  const same = state.same?.results[name][i];
  if (same && !none && same.middle !== null && signed(same.middle, unit) !== signed(row.middle, unit)) {
    box.append(make("p", { class: "more" }, `Today's town in this future: ${signed(same.middle, unit)}`));
  }
  const places = state.cell.places.filter((p) => PLACE_RESULTS[name]?.includes(p.result));
  if (places.length) {
    box.append(make("ul", {}, ...places.map((p) => {
      const there = p.years[i];
      const text = there.middle === null ? verdict(there, 1)[0].slice(2).toLowerCase() || "little change"
        : `${signed(there.middle, unit)}${unitOf(unit)}`;
      return make("li", {}, `Where there ${/s$/.test(p.place) ? "are" : "is"} ${p.place}${p.result === "river_birds" ? ", river birds" : ""}: `, make("b", {}, text));
    })));
  }
  const note = state.cell.notes[row.note];
  const why = make("details", {}, make("summary", {}, "Why"), make("p", { class: "more" }, note.reason));
  if (row.label !== "not connected") why.append(make("p", { class: "more" }, `${EVIDENCE[row.evidence]}.`));
  if (note.inputs) why.append(make("p", { class: "more" }, `Assumed, not measured: ${note.inputs.replaceAll("_", " ")}.`));
  why.open = state.open?.has(name) ?? false;
  why.addEventListener("toggle", () => { (state.open ??= new Set())[why.open ? "add" : "delete"](name); });
  box.append(why);
  return box;
}

// The charts

const W = 560, H = 230, LEFT = 44, RIGHT = 10, TOP = 10, BOTTOM = 24;

function ticks(low, high) {
  const rough = (high - low) / 4 || 1;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= rough);
  const out = [];
  for (let v = Math.floor(low / step) * step; v < high + step * 0.999; v += step) out.push(Math.round(v * 1e6) / 1e6);
  return out;
}

const compact = (v) => (Math.abs(v) >= 1e6 ? `${+(v / 1e6).toFixed(1)}M` : Math.abs(v) >= 1e4 ? `${+(v / 1e3).toFixed(0)}K` : v.toLocaleString("en-US")).replace("-", "−");

function frame(heading, about, low, high, width) {
  const box = make("article", { class: "chart" }, make("h3", {}, heading), make("p", {}, about));
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `${heading}, 2026 to 2100. The table below has the numbers.`);
  const marks = ticks(low, high), bottom = marks[0], top = marks.at(-1);
  svg.scaleX = (i) => LEFT + (i / 74) * (width - LEFT - RIGHT);
  svg.scaleY = (v) => H - BOTTOM - ((v - bottom) / (top - bottom)) * (H - TOP - BOTTOM);
  for (const v of marks) {
    draw("line", { x1: LEFT, x2: width - RIGHT, y1: svg.scaleY(v), y2: svg.scaleY(v), stroke: v === 0 ? "#6b675f" : "#303030" }, svg);
    draw("text", { x: LEFT - 6, y: svg.scaleY(v) + 4, "text-anchor": "end" }, svg).textContent = compact(v);
  }
  for (const year of width > 450 ? [2026, 2040, 2060, 2080, 2100] : [2026, 2060, 2100]) {
    draw("text", { x: svg.scaleX(year - 2026), y: H - 6, "text-anchor": year === 2026 ? "start" : year === 2100 ? "end" : "middle" }, svg).textContent = year;
  }
  box.append(svg);
  return [box, svg];
}

const line = (svg, values, from = 0) => values.map((v, i) => `${i ? "L" : "M"}${svg.scaleX(i + from).toFixed(1)},${svg.scaleY(v).toFixed(1)}`).join("");
const band = (svg, low, high, from = 0) => `${line(svg, high, from)}${line(svg, low, from).slice(0).split(/(?=[ML])/).reverse().map((p) => `L${p.slice(1)}`).join("")}Z`;

function follow(svg, rows) {
  draw("line", { class: "now", y1: TOP, y2: H - BOTTOM, stroke: "#ffde59", "stroke-width": 1.5 }, svg);
  const at = (event) => {
    const box = svg.getBoundingClientRect(), width = svg.viewBox.baseVal.width;
    // The drawing keeps its shape inside its box, so find where it starts and how large it is drawn
    const scale = Math.min(box.width / width, box.height / H);
    const x = (event.clientX - box.left - (box.width - width * scale) / 2) / scale;
    return Math.max(0, Math.min(74, Math.round(((x - LEFT) / (width - LEFT - RIGHT)) * 74)));
  };
  svg.addEventListener("pointermove", (event) => tip(event, `${2026 + at(event)}`, rows(at(event))));
  svg.addEventListener("pointerleave", () => { $("tip").hidden = true; });
  svg.addEventListener("click", (event) => { stop(); state.year = 2026 + at(event); atYear(); });
}

function charts() {
  const { cell, same } = state, w = cell.water;
  const most = Math.max(...w.needed.middle);
  const [supply, a] = frame("Where the town's water comes from", "Acre feet a year", 0, most, W);
  const defs = draw("defs", {}, a);
  const hatch = draw("pattern", { id: "hatch", width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
  draw("rect", { width: 7, height: 7, fill: "#0b0b0c" }, hatch);
  draw("rect", { width: 2, height: 7, fill: "#fbf9f1" }, hatch);
  let floor = cell.years.map(() => 0);
  for (const [key, , read] of SOURCES) {
    const roof = floor.map((v, i) => v + read(w, "middle", i));
    if (roof.some((v, i) => v - floor[i] > 1)) {
      draw("path", { d: band(a, floor, roof), fill: key === "missing" ? "url(#hatch)" : `var(--${key})`, stroke: "#0b0b0c", "stroke-width": 1.5 }, a);
    }
    floor = roof;
  }
  follow(a, (i) => SOURCES.map(([key, name, read]) => [key, count(read(w, "middle", i)), name]).reverse());

  const [stored, b] = frame("Water in storage", "Acre feet under Avra Valley, with the range", 0, Math.max(...w.stored.high, ...(same?.water.stored.middle ?? [])), 380);
  draw("path", { d: band(b, w.stored.low, w.stored.high), fill: "var(--stored)", opacity: 0.18 }, b);
  if (same) draw("path", { d: line(b, same.water.stored.middle), ...DASHED }, b);
  draw("path", { d: line(b, w.stored.middle), fill: "none", stroke: "var(--stored)", "stroke-width": 2 }, b);
  follow(b, (i) => [["stored", count(w.stored.middle[i]), `in storage (${count(w.stored.low[i])} to ${count(w.stored.high[i])})`],
    ...(same ? [["dash", count(same.water.stored.middle[i]), "today's town in this future"]] : [])]);
  $("charts").replaceChildren(supply, stored, valley(cell, same));
  if (same) {
    stored.querySelector("p").append(". Dashed: today's town in this future");
    if ($("charts").lastChild.querySelector("svg")) $("charts").lastChild.querySelector("p").append(". Dashed: today's town in this future");
  }
}

const DASHED = { fill: "none", stroke: "#a39e94", "stroke-width": 1.5, "stroke-dasharray": "6 4" };

/** The Avra Valley water table. Years with only a direction leave a gap, so no line is drawn without a number behind it. */
function valley(cell, same) {
  const rows = cell.results.avra_groundwater, heading = "Water table under Avra Valley";
  const known = rows.filter((r) => r.middle !== null);
  if (known.length < 2) {
    return make("article", { class: "chart" }, make("h3", {}, heading), make("p", {}, "Feet, against today"),
      make("div", { class: "none" }, `${verdict(rows.at(-1), 1)[0]} by 2100. No number: the model did not match the state's model well enough here.`));
  }
  const other = same?.results.avra_groundwater ?? [];
  const all = [...known, ...other.filter((r) => r.middle !== null)];
  const [box, svg] = frame(heading, "Feet, against today, with the range. Rough before 2060", Math.min(0, ...known.map((r) => r.low), ...all.map((r) => r.middle)),
    Math.max(0, ...known.map((r) => r.high), ...all.map((r) => r.middle)), 380);
  const runs = (list) => list.reduce((out, r, i) => {
    if (r.middle === null) return out;
    if (i && list[i - 1].middle !== null) out.at(-1).rows.push(r); else out.push({ from: i, rows: [r] });
    return out;
  }, []);
  for (const { from, rows: r } of runs(rows)) {
    draw("path", { d: band(svg, r.map((q) => q.low), r.map((q) => q.high), from), fill: "var(--ground)", opacity: 0.18 }, svg);
  }
  for (const { from, rows: r } of runs(other)) draw("path", { d: line(svg, r.map((q) => q.middle), from), ...DASHED }, svg);
  for (const { from, rows: r } of runs(rows)) {
    draw("path", { d: line(svg, r.map((q) => q.middle), from), fill: "none", stroke: "var(--ground)", "stroke-width": 2 }, svg);
  }
  const text = (r) => (r.middle === null ? verdict(r, 1)[0].replace(/^[▲▼] /, "") : `${signed(r.middle, "feet")} feet`);
  follow(svg, (i) => [["ground", text(rows[i]), rows[i].middle === null ? "no number" : `(${signed(rows[i].low, "feet")} to ${signed(rows[i].high, "feet")})`],
    ...(same ? [["dash", text(other[i]), "today's town in this future"]] : [])]);
  if (known.length < rows.length) box.querySelector("p").append(". The line stops where only a direction is known");
  return box;
}

function table() {
  const { cell } = state, w = cell.water;
  const columns = [["Needed", (i) => w.needed.middle[i]], ...SOURCES.map(([, name, read]) => [name, (i) => read(w, "middle", i)]),
    ["In storage", (i) => w.stored.middle[i]]];
  const feet = (name) => (i) => { const r = cell.results[name][i]; return r.middle === null ? r.label : signed(r.middle, "feet"); };
  const head = ["Year", ...columns.map(([name]) => name), "Avra Valley water table, feet", "City water table, feet"];
  const rows = cell.years.map((year, i) => [year, i]).filter(([year]) => year < 2030 || year % 5 === 0);
  $("table").replaceChildren(make("tr", {}, ...head.map((h) => make("th", { scope: "col" }, h))), ...rows.map(([year, i]) =>
    make("tr", {}, make("th", { scope: "row" }, String(year)), ...columns.map(([, read]) => make("td", {}, count(read(i)))),
      make("td", {}, feet("avra_groundwater")(i)), make("td", {}, feet("groundwater")(i)))));
}

// Hover and play

const HUES = { river: "var(--river)", stored: "var(--stored)", ground: "var(--ground)", missing: "#fbf9f1", dash: "#a39e94" };

function tip(event, heading, rows) {
  const box = $("tip");
  box.replaceChildren(make("b", {}, heading), ...rows.map(([key, value, name]) => {
    const row = make("div", {});
    if (key) row.append(make("i", { style: `background:${HUES[key]}` }));
    row.append(make("b", {}, value), ` ${name}`);
    return row;
  }));
  box.hidden = false;
  const size = box.getBoundingClientRect();
  box.style.left = `${Math.min(event.clientX + 14, innerWidth - size.width - 8)}px`;
  box.style.top = `${Math.max(8, Math.min(event.clientY + 14, innerHeight - size.height - 8))}px`;
}

function hover(node, read) {
  node.addEventListener("pointermove", (event) => tip(event, ...read()));
  node.addEventListener("pointerleave", () => { $("tip").hidden = true; });
}

function stop() {
  clearInterval(state.timer);
  state.timer = null;
  $("play").textContent = "Play";
}

$("play").addEventListener("click", () => {
  if (state.timer) return stop();
  if (state.year >= 2100) state.year = 2026;
  $("play").textContent = "Pause";
  atYear();
  state.timer = setInterval(() => {
    state.year += 1;
    atYear();
    if (state.year >= 2100) stop();
  }, 140);
});
$("year").addEventListener("input", (event) => { stop(); state.year = Number(event.target.value); atYear(); });
$("reset").addEventListener("click", () => choose({}));

try {
  [state.today, state.choices] = await Promise.all([get("today"), get("choices")]);
  buttons();
  render();
} catch (error) {
  say(`The display could not load: ${error.message}`, true);
}
