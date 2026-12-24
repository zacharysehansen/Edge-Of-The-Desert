"""Ensemble, the 1,296 stored runs and the headlines (ticket 19).

Rule: methodology, "Ensemble and headlines, fixed before running (December 21,
2026)", commit abbeeed. In short:

- Members are the five climate runs of a setting, each with the 50 bootstrap
  parameter sets of the stand in (engine/ensemble_params.json) for the outputs
  the budget gives, and alone for the rest. Business as usual runs on the same
  members.
- The line is the median over members, the band the 10th to 90th percentile.
- A member is helped (harmed) when the policy's 2071 to 2100 mean beats (trails)
  business as usual's on the same member by more than the page's "same". A
  climate run counts when at least half of its parameter sets do.
- A second comparison sets the policy's median against business as usual with
  today's climate held steady.
- Years until: the first year the median crosses each threshold.

    python -m engine.ensemble          # compute, check and store all 1,296
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from engine import demand, greenness, groundwater as gw, scenarios, supply, wells
from engine.contract import output_record
from pipeline import budget2 as b2

HERE = Path(__file__).parent
PARAMS_PATH = HERE / "ensemble_params.json"
STORE_PATH = HERE / "ensemble_store.npz"
SETTINGS = [(f, d) for f in ("dry", "middle", "wet") for d in (False, True)]
LATE = (2071, 2100)
STATS = ("median", "p10", "p90")

# series kept for every member; "budget" series vary with the parameter sets
BUDGET = ("urban_groundwater", "recharge_groundwater", "urban_wells", "recharge_wells")
OTHER = ("greenness", "river", "fish", "birds", "wildfire", "fire_expected", "mammals")
SERIES = BUDGET + OTHER
ACCOUNT = {"greenness": "greenness", "river": "river_flow", "fish": "fish_miles", "birds": "birds",
           "wildfire": "fire_class", "fire_expected": "fire_expected", "mammals": "mammals"}
# outputs scored for helps: the series it is scored on, which way is better, and "same"
SCORED = {
    "urban_groundwater": ("urban_groundwater", "lower", None),  # None: the engine's same_ft
    "recharge_groundwater": ("recharge_groundwater", "lower", None),
    "greenness": ("greenness", "higher", 1.0),
    "river": ("river", "higher", gw.RIVER_SAME_AF),
    "fish": ("fish", "higher", gw.RIVER_SAME_MILES),
    "birds": ("birds", "higher", 1.0),
    "wildfire": ("fire_expected", "lower", "1%"),
    "mammals": ("mammals", "higher", 1.0),
}
# years until: (series, crossing, threshold); "half2026" is half of business as usual's 2026 median
THRESHOLDS = {
    "city_wells_10pct": ("urban_wells", "above", 0.10),
    "recharge_wells_10pct": ("recharge_wells", "above", 0.10),
    "fish_half": ("fish", "below", "half2026"),
    "wildfire_high": ("wildfire", "at_or_above", 3.0),
    "greenness_90": ("greenness", "below", 90.0),
    "birds_90": ("birds", "below", 90.0),
    "mammals_90": ("mammals", "below", 90.0),
}
# W direction checks: (scenario, output, must it move the right way in every member of the middle future).
# As written (abbeeed) W-5 was to raise greenness, but the greenness method fixed on 2026-12-09 adds harvested
# rain back to water use, so W-5 leaves greenness unchanged by construction and that check failed. Amendment
# after the run (2026-12-21): W-5 is checked on the city's water table, and greenness only for no wrong way.
W_CHECKS = (("W-1", "recharge_groundwater", True), ("W-2", "fish", True), ("W-3", "urban_groundwater", True),
            ("W-4", "urban_groundwater", True), ("W-5", "urban_groundwater", True), ("W-5", "greenness", False))


def combinations() -> list[tuple[str, ...]]:
    """Every policy combination, at most one per family: 6 x 6 x 6 = 216, business as usual first."""
    codes = [s["code"] for s in scenarios.load()["scenarios"]]
    fam = {f: [None] + [c for c in codes if scenarios.family(c) == f] for f in scenarios.FAMILIES}
    return [tuple(c for c in combo if c) for combo in itertools.product(*fam.values())]


@lru_cache(maxsize=1)
def params() -> list[dict]:
    return json.loads(PARAMS_PATH.read_text())["sets"]


@lru_cache(maxsize=1)
def _wells_margin() -> dict:
    """Each zone's wells counted from 2026 on, as depth to reach minus starting depth to water, sorted.
    No well is registered after 2025, so the count is the same in every projected year."""
    out = {}
    for zone, w in wells.load()["wells"].items():
        keep = w["from_year"] <= gw.START
        out[zone] = np.sort((w["depth_ft"] - w["start_dtw_ft"])[keep])
    return out


def wells_share(zone: str, depth: np.ndarray, dtw_ref: float) -> np.ndarray:
    """Share of wells at risk, as engine.wells.at_risk gives it, for depths of any shape."""
    m = _wells_margin()[zone]
    return np.searchsorted(m, np.asarray(depth) - dtw_ref, side="right") / len(m)


def members(codes, future: str, drought: bool) -> dict[str, np.ndarray]:
    """Every member's series: budget series (runs, sets, years), the others (runs, years)."""
    d = gw.load()
    area, _, zone_of = gw._model()
    sets = params()
    P = np.array([[s["params"][n] for n in b2.NAMES] for s in sets])
    runs = list(d["channel_af"][gw._key(future, drought)])
    out = {k: [] for k in SERIES}
    for run_id in runs:
        x = gw.inputs(list(codes), future, drought, run_id)
        net2 = b2.merge(x["recharge"] - x["pumping"])
        keep = x["years"] >= gw.START
        depth = []
        for p, s in zip(P, sets):
            r = b2.run(area, p, net2, x["years"], h0=np.array(s["h_end_2024"]))
            rise = (r["H"] - np.array(s["h_ref"]))[:, zone_of]
            depth.append((np.array(d["dtw_ref_ft"]) - rise)[keep])
        depth = np.array(depth)  # sets, years, 3 zones
        for key, zone in gw.OUTPUTS.items():
            i = gw.ZI[zone]
            out[key].append(depth[:, :, i])
            out[key.replace("groundwater", "wells")].append(wells_share(zone, depth[:, :, i], d["dtw_ref_ft"][i]))
        for key, acct in ACCOUNT.items():
            out[key].append(x["accounts"][acct][keep])
    return {k: np.array(v) for k, v in out.items()}


def _flat(v: np.ndarray) -> np.ndarray:
    """Members by years."""
    return v.reshape(-1, v.shape[-1])


def lines(m: dict) -> dict[str, np.ndarray]:
    """Median, 10th and 90th percentile line of each series: (3, years)."""
    return {k: np.percentile(_flat(v), [50, 10, 90], axis=0) for k, v in m.items()}


def _late(v: np.ndarray, years: np.ndarray) -> np.ndarray:
    sel = (years >= LATE[0]) & (years <= LATE[1])
    return v[..., sel].mean(axis=-1)


def _same(key: str, bau_late: np.ndarray) -> np.ndarray | float:
    same = SCORED[key][2]
    if same is None:
        return gw.load()["same_ft"]
    if same == "1%":
        return 0.01 * np.abs(bau_late)
    return same


def helps(m: dict, bau: dict, years: np.ndarray) -> dict[str, dict]:
    """Per output: climate runs helped and harmed, and the member shares."""
    out = {}
    for key, (series, better, _) in SCORED.items():
        s, b = _late(m[series], years), _late(bau[series], years)
        diff = (s - b) if better == "higher" else (b - s)
        same = _same(key, b)
        helped, harmed = diff > same, diff < -same
        if helped.ndim == 2:  # runs x sets: a run counts when at least half its sets do
            run_help, run_harm = helped.mean(axis=1) >= 0.5, harmed.mean(axis=1) >= 0.5
        else:
            run_help, run_harm = helped, harmed
        out[key] = {"runs_helped": int(run_help.sum()), "runs_harmed": int(run_harm.sum()), "runs": int(len(run_help)),
                    "members_helped": float(helped.mean()), "members_harmed": float(harmed.mean()),
                    "median_change": float(np.median(diff))}
    return out


def _crossed(v: np.ndarray, how: str, thr: float) -> np.ndarray:
    if how == "above":
        return v > thr
    if how == "at_or_above":
        return v >= thr - 1e-9
    return v < thr


def years_until(m: dict, med: dict, bau_med: dict, years: np.ndarray) -> dict[str, dict]:
    """First year the median crosses each threshold, and the share of members that cross by 2100."""
    out = {}
    for name, (series, how, thr) in THRESHOLDS.items():
        if thr == "half2026":
            thr = 0.5 * float(bau_med[series][0][0])
        c = _crossed(med[series][0], how, thr)
        first = int(years[np.argmax(c)]) if c.any() else None
        share = float(_crossed(_flat(m[series]), how, thr).any(axis=1).mean())
        out[name] = {"threshold": thr, "first_year": first, "members_crossing": share}
    return out


@contextlib.contextmanager
def steady_climate():
    """Business as usual with today's climate held: rain, heat and channel recharge at 2020 to 2024,
    CAP deliveries at the town's 2020 to 2024 deliveries. Population grows as usual."""
    saved = (demand.climate, greenness.climate, supply.cap_delivery, gw.load)
    d = copy.deepcopy(gw.load())
    n = len(d["years"])
    zeros, ones = np.zeros(n), np.ones(n)
    for runs in d["channel_af"].values():
        for r in runs:
            runs[r] = [list(d["base_channel_af"])] * n
    gw.load = lambda: d
    demand.climate = lambda *a: {"dtemp_f": zeros, "drain_in": zeros}
    greenness.climate = lambda *a: {"dtemp_f": zeros, "summer_rain_ratio": ones, "winter_rain_ratio": ones}
    supply.cap_delivery = lambda *a, **k: d["town"]["cap_delivered_af"]
    try:
        yield
    finally:
        demand.climate, greenness.climate, supply.cap_delivery, gw.load = saved


def _setting(si: int) -> tuple:
    """Every combination in one climate setting: lines, helps, years until and W checks."""
    combos = combinations()
    years = np.arange(gw.START, 2101)
    L = np.zeros((len(combos), len(SERIES), 3, len(years)), np.float32)
    H = {}  # (combo, setting) -> helps
    Y = {}  # (combo, setting) -> years until
    W = {}  # W direction results
    f, dr = SETTINGS[si]
    bau = members((), f, dr)
    bau_l = lines(bau)
    for ci, combo in enumerate(combos):
        m = bau if not combo else members(combo, f, dr)
        ml = bau_l if not combo else lines(m)
        for k, key in enumerate(SERIES):
            L[ci, k] = ml[key]
        H[ci, si] = helps(m, bau, years)
        Y[ci, si] = years_until(m, ml, bau_l, years)
        for code, key, must in W_CHECKS:
            if combo != (code,):
                continue
            series, better, _ = SCORED[key]
            s, b = _late(m[series], years), _late(bau[series], years)
            diff = (s - b) if better == "higher" else (b - s)
            W[code, key, f, dr] = {"must_move": must, "all_right_way": bool((diff > 0).all()),
                                   "any_wrong_way": bool((diff < -1e-6).any()), "min": float(diff.min())}
    print(f"{f} {'drought' if dr else ''} done", flush=True)
    return L, H, Y, W


def _steady() -> np.ndarray:
    with steady_climate():
        steady = lines(members((), "middle", False))
    return np.array([steady[k] for k in SERIES], np.float32)


def build() -> dict:
    """Every combination in every setting, with business as usual and the steady baseline.
    One process per climate setting; the settings do not depend on each other."""
    with ProcessPoolExecutor(len(SETTINGS)) as pool:
        parts = pool.map(_setting, range(len(SETTINGS)))
        steady = pool.submit(_steady)  # last, so no setting runs after its climate swap
        parts, S = list(parts), steady.result()
    H, Y, W = {}, {}, {}
    for _, h, y, w in parts:
        H |= h
        Y |= y
        W |= w
    return {"combos": combinations(), "years": np.arange(gw.START, 2101), "lines": np.stack([p[0] for p in parts], axis=1),
            "helps": H, "until": Y, "w_checks": W, "steady": S}


def check(st: dict) -> list[str]:
    """Problems with a store; empty when it may be used."""
    problems = []
    L, combos = st["lines"], st["combos"]
    if L.shape[:2] != (216, 6) or len(combos) != 216:
        problems.append(f"store holds {L.shape[:2]}, want 216 combinations x 6 settings")
    if not np.isfinite(L).all():
        problems.append(f"{int((~np.isfinite(L)).sum())} values are not finite")
    tol = 1e-3
    if ((L[:, :, :, 0] < L[:, :, :, 1] - tol) | (L[:, :, :, 0] > L[:, :, :, 2] + tol)).any():
        problems.append("a median lies outside its band")
    for (code, key, f, dr), r in st["w_checks"].items():
        if r["any_wrong_way"]:
            problems.append(f"{code} moves {key} the wrong way in some member ({f}, drought {dr})")
        if r["must_move"] and f == "middle" and not dr and not r["all_right_way"]:
            problems.append(f"{code} does not move {key} the right way in every member (middle)")
    return problems


def save(st: dict) -> None:
    meta = {"combos": [list(c) for c in st["combos"]], "settings": [[f, d] for f, d in SETTINGS],
            "series": list(SERIES), "stats": list(STATS), "years": st["years"].tolist(),
            "helps": {f"{ci}|{si}": v for (ci, si), v in st["helps"].items()},
            "until": {f"{ci}|{si}": v for (ci, si), v in st["until"].items()},
            "w_checks": [dict(code=c, output=k, future=f, drought=d, **v) for (c, k, f, d), v in st["w_checks"].items()],
            "problems": check(st),
            "source": "engine/ensemble.py, rule commit abbeeed"}
    np.savez_compressed(STORE_PATH, lines=st["lines"], steady=st["steady"], meta=np.array(json.dumps(meta)))


@lru_cache(maxsize=1)
def store() -> dict | None:
    if not STORE_PATH.exists():
        return None
    z = np.load(STORE_PATH)
    meta = json.loads(str(z["meta"]))
    return {"lines": z["lines"], "steady": z["steady"], **meta,
            "index": {tuple(c): i for i, c in enumerate(meta["combos"])}}


def _key_combo(codes) -> tuple[str, ...]:
    order = {f: i for i, f in enumerate(scenarios.FAMILIES)}
    return tuple(sorted(codes, key=lambda c: order[scenarios.family(c)]))


def headline(codes, future: str, drought: bool) -> dict:
    """Helps in N of the setting's runs and N of 30 futures, years until, and the steady comparison."""
    st = store()
    ci = st["index"][_key_combo(codes)]
    si = st["settings"].index([future, drought])
    years = np.array(st["years"])
    late = (years >= LATE[0]) & (years <= LATE[1])
    h = st["helps"][f"{ci}|{si}"]
    out = {"basis": "against business as usual under the same climate runs, so only the policy differs",
           "outputs": {}, "until": st["until"][f"{ci}|{si}"],
           "until_bau": st["until"][f"{st['index'][()]}|{si}"]}
    for key, (series, better, _) in SCORED.items():
        k = st["series"].index(series)
        helped30 = sum(st["helps"][f"{ci}|{s}"][key]["runs_helped"] for s in range(len(SETTINGS)))
        harmed30 = sum(st["helps"][f"{ci}|{s}"][key]["runs_harmed"] for s in range(len(SETTINGS)))
        med = float(st["lines"][ci, si, k, 0][late].mean())
        steady = float(st["steady"][k, 0][late].mean())
        out["outputs"][key] = h[key] | {
            "futures_helped": helped30, "futures_harmed": harmed30, "futures": 5 * len(SETTINGS),
            "against_steady": {"change": med - steady,
                               "basis": "against business as usual with today's climate held steady, "
                                        "so the change includes the climate future"}}
    return out


def result(codes, future: str = "middle", drought: bool = False) -> dict:
    """The run the page shows: engine.groundwater.run with its lines taken from the stored ensemble."""
    res = gw.run(list(codes), future, drought)
    st = store()
    if st is None:
        return res
    ci = st["index"][_key_combo(codes)]
    bi = st["index"][()]
    si = st["settings"].index([future, drought])
    years = res["years"]
    d = gw.load()
    same = {"urban_groundwater": d["same_ft"], "recharge_groundwater": d["same_ft"], "greenness": 1.0,
            "river": gw.RIVER_SAME_AF, "fish": gw.RIVER_SAME_MILES, "birds": 1.0, "mammals": 1.0, "wildfire": 0.5}
    for key, out in res["outputs"].items():
        k = st["series"].index(key)
        med, lo, hi = (st["lines"][ci, si, k, j].astype(float) for j in range(3))
        base = st["lines"][bi, si, k, 0].astype(float)
        diff = (med - base) if out["better"] == "lower" else -(med - base)
        verdicts = [gw._verdict(x, "lower", same[key]) for x in diff]
        span = (float(min(lo.min(), base.min())), float(max(hi.max(), base.max())))
        out.update({"scenario": med.tolist(), "bau": base.tolist(), "band_low": lo.tolist(), "band_high": hi.tolist(),
                    "verdicts": verdicts, "line": "median of the ensemble, band 10th to 90th percentile",
                    "final": {"scenario": float(med[-1]), "bau": float(base[-1]), "diff": float(med[-1] - base[-1]),
                              "verdict": verdicts[-1]},
                    "records": [dict(output_record(key, float(v), display_min=span[0], display_max=span[1],
                                                   band_low=float(l), band_high=float(h)), year=int(y))
                                for y, v, l, h in zip(years, med, lo, hi)]})
        if "wells" in out:
            zone = gw.OUTPUTS[key]
            wk = st["series"].index(key.replace("groundwater", "wells"))
            sc, bu = st["lines"][ci, si, wk, 0].astype(float), st["lines"][bi, si, wk, 0].astype(float)
            thr = out["wells"]["threshold"]
            out["wells"].update({"scenario_share": sc.tolist(), "bau_share": bu.tolist(),
                                 "first_past": {"scenario": wells.first_year_past(years, sc, thr),
                                                "bau": wells.first_year_past(years, bu, thr)},
                                 "counted": int(len(_wells_margin()[zone]))})
    res["headlines"] = headline(codes, future, drought)
    for key, nm in gw.not_modeled(list(codes)).items():
        if nm["only"] and key in res["headlines"]["outputs"]:
            res["headlines"]["outputs"][key]["not_modeled"] = True
    return res


def main() -> None:
    st = build()
    problems = check(st)
    save(st)
    store.cache_clear()
    print(f"stored {STORE_PATH.name}: {STORE_PATH.stat().st_size / 1e6:.1f} MB")
    print("checks:", "pass" if not problems else problems)


if __name__ == "__main__":
    main()
