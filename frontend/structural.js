/**
 * structural.js — metadata re-exports for the UI.
 *
 * Phase 4 moved all inference to the Python engine (engine/server.py).
 * This file now only exports the presentation metadata that ui.js reads
 * from structural_params.json — no arithmetic runs in the browser.
 */

import structuralParams from './structural_params.json' with { type: 'json' };

const levers = structuralParams.levers ?? [];

export const LEVER_INFO = Object.fromEntries(
    levers.map(l => [l.id, {
        id: l.id,
        slider: l.slider,
        output: l.output,
        kind: l.kind,
        tier: l.tier,
        mechanism: l.mechanism ?? '',
        evidence: l.evidence ?? '',
        path: l.path ?? '',
        sign: l.sign ?? '+',
    }])
);

export const CLIMATE_ONLY_OUTPUTS = structuralParams.climate_only_outputs ?? [];

export const PARAM_BANDS = Object.fromEntries(
    Object.entries(structuralParams.constants ?? {})
        .filter(([, v]) => typeof v === 'object' && v !== null && Array.isArray(v.band))
        .map(([k, v]) => [k, { lo: v.band[0], hi: v.band[1], point: v.value ?? 0 }])
);
