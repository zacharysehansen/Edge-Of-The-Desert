# 14 — Parse and ingest boundary-condition data (OEO + CRSS)

**What to build:** Scripts that parse the acquired projection files into clean, version-controlled CSVs. (a) `data/raw/projections/AZ_OEO_All_Series_2025-2060.zip` → Pima County population by series (low/medium/high), annual, to `data/processed/projections/pima_population_oeo.csv`. (b) `data/raw/crss/FEIS_AppM_LowerBasin_DemandSchedule.pdf` → Arizona CAP and Mead depletion schedules by priority class, annual 2027–2060, to `data/processed/projections/az_depletions_crss.csv` (extracted via `pdftotext -layout`). These become the business-as-usual reference trajectories that the population and Lake Mead controls deviate from.

**Blocked by:** None — can start immediately.

**Status:** done

- [x] OEO zip is extracted and Pima County series (low/medium/high) written to a clean CSV with columns: year, low, medium, high
- [x] Medium series matches the values in PHASE4.md §4.6 (2025: 1,093,761 → 2060: 1,143,575)
- [x] CRSS PDF is parsed via `pdftotext -layout` and Arizona depletion schedules written to CSV
- [x] CSV columns include: year, user/priority class, depletion (KAF)
- [x] Both CSVs are written to `data/processed/projections/`
- [x] A verification script prints summary statistics matching the values cited in PHASE4.md

**Implementation notes (2026-09-23):**
- Parsers already built in Phase 4 kickoff: `scripts/phase4/parse_oeo_population.py` and `scripts/phase4/parse_crss_depletions.py`
- OEO: 36 rows (2025–2060), all 15 verification checkpoints (5 years × 3 series) PASS exactly
- CRSS: 3,400 rows across 17 Arizona tables (M-3a through M-6i), 4 priority classes, 34 years (2027–2060)
- CRSS priority totals show ±1–2 AF rounding deltas vs. PDF's pre-rounded totals (max delta +2 on 570K+ AF base); individual user records and CAP schedule match exactly
- AZ total 2027 = 2,800,001 AF vs. 2,800,000 apportionment (±1 rounding)
