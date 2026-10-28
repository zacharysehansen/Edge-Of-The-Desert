// check_frontend.mjs — load the frontend the way a BROWSER does, and render it.
//
// Phase 4 rewrote models.js to fetch from the engine API instead of running
// ONNX in-browser, and retired catalog.js and structural.js. This check still
// verifies that the frontend modules load without Node-only globals and that
// ui.init() renders text nodes.
//
// Run:  node scripts/phase3/check_frontend.mjs

import { fileURLToPath } from 'node:url';
import path from 'node:path';

// ── the DOM, in about twenty lines ───────────────────────────────────────────
const make = (tag) => {
    const el = {
        tagName: tag, children: [], style: {}, dataset: {}, className: '', title: '',
        classList: { add() {}, remove() {}, toggle() {} }, _text: '',
        setAttribute() {}, removeAttribute() {}, addEventListener() {},
        appendChild(c) { this.children.push(c); return c; },
        append(...c) { this.children.push(...c); },
        insertBefore(c) { this.children.push(c); return c; },
        querySelector: () => null, querySelectorAll: () => [], remove() {},
    };
    Object.defineProperty(el, 'textContent', {
        get: () => el._text,
        set: (v) => { el._text = String(v); el.children.length = 0; },
    });
    Object.defineProperty(el, 'innerHTML', {
        get: () => el._text, set: (v) => { el._text = String(v); },
    });
    return el;
};
const byId = new Map();
globalThis.document = {
    createElement: make,
    createTextNode: (t) => { const n = make('#text'); n.textContent = t; return n; },
    getElementById: (id) => {
        if (!byId.has(id)) byId.set(id, make('div'));
        return byId.get(id);
    },
    querySelector: () => null, querySelectorAll: () => [], addEventListener() {},
    body: make('body'), documentElement: make('html'),
};
globalThis.window = {
    addEventListener() {},
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    location: { protocol: 'http:', host: 'localhost:8765' },
};
// API calls will fail in this headless environment — that's expected.
// The check is about module loading and rendering, not API connectivity.
globalThis.fetch = async () => { throw new Error('fetch is stubbed in check_frontend'); };

// ── make Node look like a browser ────────────────────────────────────────────
const NODE_ONLY = ['process', 'require', '__dirname', '__filename', 'Buffer', 'global'];
const saved = {};
for (const key of NODE_ONLY) {
    if (key in globalThis) { saved[key] = globalThis[key]; delete globalThis[key]; }
}
const restore = () => { for (const [k, v] of Object.entries(saved)) globalThis[k] = v; };

const fail = (msg, err) => {
    restore();
    console.error(`\nFAIL  ${msg}`);
    if (err) console.error(`      ${err.constructor.name}: ${err.message}`);
    if (err instanceof ReferenceError) {
        console.error('\nA ReferenceError at module load means the frontend references a');
        console.error("Node-only global unguarded. Use `typeof x !== 'undefined'`, never");
        console.error('`x?.` — optional chaining does not guard an undeclared identifier.');
    }
    globalThis.process?.exit?.(1);
    throw err ?? new Error(msg);
};

console.log('=== frontend, loaded as a browser sees it ===\n');

// Imported one at a time so a failure names the module that actually broke.
for (const mod of ['state.js', 'models.js']) {
    try {
        await import(`../../frontend/${mod}`);
        console.log(`  ok    ${mod}`);
    } catch (err) { fail(`${mod} does not load in a browser`, err); }
}

let ui;
try {
    ui = await import('../../frontend/ui.js');
    console.log('  ok    ui.js');
} catch (err) { fail('ui.js does not load in a browser', err); }

try {
    await ui.init();
} catch (err) {
    // init() reaching the network is expected here; a ReferenceError is not.
    if (err instanceof ReferenceError) fail('ui.init() threw a ReferenceError', err);
}

const walk = (el, out = []) => {
    if (el._text && el._text.trim()) out.push(el._text.trim());
    for (const child of el.children ?? []) walk(child, out);
    return out;
};
let rendered = 0;
const panels = [];
for (const [id, el] of byId) {
    const text = walk(el);
    rendered += text.length;
    if (text.length) panels.push(`${id} (${text.length})`);
}

restore();

if (rendered === 0) {
    console.error('\nFAIL  ui.init() rendered nothing. The modules loaded but the page is blank.');
    process.exit(1);
}
console.log(`\n  rendered ${rendered} text nodes across ${panels.length} panels: ${panels.join(', ')}`);
console.log('\nFrontend loads and renders with no Node-only globals available.');
