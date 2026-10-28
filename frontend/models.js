/**
 * models.js — API client that replaces in-browser ONNX inference.
 *
 * The Python engine (engine/server.py) owns all inference: Layers 1–3
 * plus the structural arithmetic.  This module sends slider state to
 * the API and populates the same `state.outputs` structure the UI reads.
 *
 * Run the server:  python -m engine.server --port 8765
 * Then open:       http://localhost:8765/frontend/index.html
 */

import {
    OUTPUT_STATS,
    ZERO_DELTAS,
    state,
    normalizeOutput,
    computeDelta,
} from './state.js';

const MODEL_KEYS = ["grace", "ndvi", "groundwater", "surface_water", "wildfire", "wildlife"];

const API_BASE = typeof window !== 'undefined'
    ? `${window.location.protocol}//${window.location.host}`
    : 'http://localhost:8765';

let _ready = false;

async function _post(path, body) {
    const r = await fetch(`${API_BASE}${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
    if (!r.ok) throw new Error(`API ${r.status}: ${await r.text()}`);
    return r.json();
}

async function loadModels(onModelReady) {
    console.log('[EotD] models.js: connecting to engine API...');

    try {
        await calibrateBaselines();
        _ready = true;
        for (const key of MODEL_KEYS) onModelReady(key, true);
        console.log('[EotD] All models ready via engine API.');
    } catch (err) {
        console.error('[EotD] Engine API not reachable:', err?.message ?? err);
        for (const key of MODEL_KEYS) onModelReady(key, false);
    }
}

async function calibrateBaselines(
    month = state.month,
    durationMonths = state.scenarioDurationMonths,
) {
    const result = await _post('/api/baseline', {
        month,
        duration_months: durationMonths,
    });

    for (const key of MODEL_KEYS) {
        if (result[key]) {
            OUTPUT_STATS[key].baseline = result[key].anomaly;
        }
    }
    return OUTPUT_STATS;
}

async function runAll(
    sliderDeltas,
    month,
    durationMonths = state.scenarioDurationMonths,
) {
    if (!_ready) {
        console.warn('[EotD] Engine API not ready, skipping inference.');
        return state.outputs;
    }

    const result = await _post('/api/simulate', {
        deltas: sliderDeltas,
        month,
        duration_months: durationMonths,
    });

    for (const key of MODEL_KEYS) {
        const rec = result[key];
        if (!rec) continue;

        const rawValue = rec.anomaly;
        const stockValue = rec.value;
        const score = normalizeOutput(key, rawValue);
        const delta = computeDelta(key, score);

        const stats = OUTPUT_STATS[key];
        const span = stats.max - stats.min;
        const toPoints = (raw) => (span ? (raw / span) * 100 : 0);
        const structTotal = rec.structural_total ?? 0;
        const totalRaw = rawValue - stats.baseline;

        state.outputs[key] = {
            score,
            rawValue,
            stockValue,
            delta,
            provenance: {
                climatePoints: toPoints(totalRaw - structTotal),
                humanPoints: toPoints(structTotal),
                humanBand: null,
                levers: [],
            },
            loading: false,
            error: false,
        };
    }

    return state.outputs;
}

export { loadModels, runAll, calibrateBaselines };
