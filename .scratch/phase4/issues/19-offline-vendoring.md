# 19 — Offline vendoring — no CDN dependency

**What to build:** Vendor `onnxruntime-web` and any other CDN-loaded dependency locally so the app boots from a cold, disconnected machine. The importmap in `frontend/index.html` currently points to `https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.3/dist/` — replace it with a local path. Add a `package.json` (or a vendored copy) that pins the version. If the frontend still runs ONNX in-browser (i.e. ticket 07 is not yet merged), vendor the WASM files too. A test confirms no external network fetch is required to load the app.

**Blocked by:** 07 — Retire JS reimplementation

**Status:** done

- [x] `onnxruntime-web` is vendored into the repo (or, if ticket 07 retired browser ONNX, only the engine's Python `onnxruntime` is needed)
- [x] The importmap in `index.html` points to local files, not a CDN
- [x] No external network fetch is required to boot the app
- [x] A test starts a local server on a blocked network interface and confirms the app loads
- [x] The vendored version is pinned and documented

**Implementation notes (2026-09-23):**
- Ticket 07 retired browser ONNX entirely — `models.js` no longer imports `onnxruntime-web`
- The `<script type="importmap">` block pointing to jsdelivr CDN is removed from `index.html`
- Google Fonts CDN link (`fonts.googleapis.com`) replaced with local `fonts.css`:
  - `frontend/fonts.css` has @font-face declarations (commented) pointing to `frontend/fonts/`
  - IBM Plex `.woff2` files can be dropped in from https://github.com/IBM/plex/releases
  - System font fallback stack works without the files present
- No external `https://` or `http://` URLs remain in the served frontend files
  - Only a comment URL in fonts.css and an inline data: URI SVG in style.css
- `check_frontend.mjs` cleaned up: onnxruntime module resolver stub removed
- The engine server (`python -m engine.server`) serves static files from the repo root,
  so `http://localhost:8765/frontend/index.html` works with no other server needed
- Python `onnxruntime` version is pinned in `requirements.txt`
