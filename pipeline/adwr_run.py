"""Run ADWR's Tucson model with MODFLOW NWT, extended to 2024.

The rules were fixed in the publication before the first run (results,
"ADWR's groundwater model as an alternative", December 6, 2026):

- 1940 to 2010 runs unchanged from ADWR's input files.
- Each year 2011 to 2024 gets one stress period of 12 steps.
- Pumping at each well = its 2010 rate x (zone pumping that year / the
  model's 2010 zone pumping). Positive wells (edge inflow) stay at 2010.
- Recharge of each class (incidental, channel, effluent reach, mountain front)
  = its 2010 cell pattern scaled to the zone's total that year. Mountain front,
  and channel outside the three zones, stay at 2010.
- Constructed facility cells keep their 1940 to 1984 mean, plus the zone's
  facility recharge in proportion to their 2010 recharge above that mean, or
  spread evenly over the zone's facility cells when none was above it in 2010.
- Fixed heads (CHD) and evapotranspiration (EVT) stay at 2010.

MODFLOW NWT comes from flopy's get-modflow (MODFLOW-ORG executables 30.0),
installed at .venv/modflow/mfnwt.
"""

from __future__ import annotations

import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import adwr_model as am
from pipeline.paths import ROOT

EXE = ROOT / ".venv" / "modflow" / "mfnwt"
NAM = "tuc4010.nam"
PACKAGES = ("dis", "bas6", "upw", "wel", "evt", "chd", "rch", "nwt")
LAST_MODEL_YEAR = 2010
CBC_UNIT = 53
ZONES4 = ("recharge", "urban", "river", "")
RECHARGE_TERM = {"incidental": "recharge_incidental", "channel": "recharge_channel",
                 "effluent_reach": "recharge_effluent_reach",
                 "mountain_front": "recharge_mountain_front"}


def load(input_dir: Path):
    import flopy

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return flopy.modflow.Modflow.load(NAM, model_ws=str(input_dir), version="mfnwt",
                                          exe_name=str(EXE), load_only=list(PACKAGES),
                                          check=False, verbose=False)


def days(year: int) -> int:
    return 366 if year % 4 == 0 else 365


class Base:
    """The 2010 cell patterns everything in the test years is scaled from."""

    def __init__(self, m, zone, lat, fac: pd.DataFrame):
        self.m, self.zone = m, zone
        self.active = (m.bas6.ibound.array > 0).any(axis=0)
        rch = am.recharge_af(m)
        self.cls = am.mark_effluent_reach(am.classify_recharge(rch), zone, lat)
        k = LAST_MODEL_YEAR - am.FIRST_YEAR
        self.r2010 = rch[k]
        con = fac[fac.constructed]
        self.fac_rc = (con.row.values, con.col.values)
        self.fac_mask = np.zeros(zone.shape, bool)
        self.fac_mask[self.fac_rc] = True
        self.fac_base = np.zeros(zone.shape)
        self.fac_base[self.fac_rc] = rch[: 1985 - am.FIRST_YEAR][:, con.row.values, con.col.values].mean(axis=0)
        self.fac_excess = np.where(self.fac_mask, np.clip(self.r2010 - self.fac_base, 0, None), 0.0)
        self.wel2010 = m.wel.stress_period_data[k].copy()

    def recharge_af(self, totals: dict) -> tuple[np.ndarray, list]:
        """Cell recharge (acre feet) for one test year. totals maps (zone, term) to af."""
        out = self.r2010.copy()
        notes = []
        act = self.active
        for z in ZONES4:
            zm = (self.zone == z) & act
            # facility cells: base plus the zone's facility recharge
            fm = zm & self.fac_mask
            out[fm] = self.fac_base[fm]
            fac_total = totals.get((z, "recharge_facility"))
            if fac_total is not None and fm.any():
                w = self.fac_excess * fm
                if w.sum() <= 0:
                    w = fm.astype(float)
                    notes.append(f"facility recharge spread evenly in zone {z or 'rest'}")
                out += fac_total * w / w.sum()
            for c, term in RECHARGE_TERM.items():
                t = totals.get((z, term))
                if t is None:
                    continue
                cm = zm & (self.cls == c)
                other = cm & ~self.fac_mask
                held = self.fac_base[cm & self.fac_mask].sum()
                s = self.r2010[other].sum()
                if s <= 0:
                    if t > 0:
                        notes.append(f"no 2010 {c} cells in zone {z or 'rest'}; {t:,.0f} af dropped")
                    continue
                out[other] = self.r2010[other] * max(t - held, 0.0) / s
        return out, notes

    def wells(self, pumping: dict, year: int) -> np.recarray:
        """Well rows for one test year; pumping maps zone to af (positive)."""
        w = self.wel2010.copy()
        z = self.zone[w["i"], w["j"]]
        out_af = -w["flux"] * days(LAST_MODEL_YEAR) / am.FT3_PER_AF
        for zz in ZONES4:
            m = (z == zz) & (w["flux"] < 0)
            s = out_af[m].sum()
            if zz in pumping and s > 0:
                w["flux"][m] = w["flux"][m] * pumping[zz] / s * days(LAST_MODEL_YEAR) / days(year)
        return w


def totals_by_year(inputs: pd.DataFrame, years, scale: dict | None = None) -> dict:
    """{year: {(zone, term): af}} for the test years, with lever scaling.

    scale maps (zone, 'pumping' | 'recharge') to a factor, as in validation.
    """
    from pipeline import validation as V

    out = {}
    for y in years:
        d = {}
        for r in inputs[inputs.year == y].itertuples():
            f = 1.0
            kind = "pumping" if r.term == "pumping" else ("recharge" if r.term in V.RECHARGE_TERMS else "")
            if scale and (r.zone, kind) in scale:
                f = scale[(r.zone, kind)]
            zone = "" if pd.isna(r.zone) else r.zone
            d[(zone, r.term)] = d.get((zone, r.term), 0.0) + r.af * f
        out[y] = d
    return out


def held_terms(t: dict) -> dict:
    """Drop the terms the rules hold at 2010 (mountain front everywhere,
    channel outside the zones, edge inflow)."""
    return {k: v for k, v in t.items()
            if k[1] not in ("recharge_mountain_front", "underflow_in")
            and not (k[0] == "" and k[1] == "recharge_channel")}


def build(base: Base, test_inputs: pd.DataFrame, ws: Path, src: Path, years=range(2011, 2025),
          scale: dict | None = None, recharge_fn=None, wells_fn=None,
          save_budget: bool = False) -> list:
    """Write the extended model into ws, from a fresh load of ADWR's files in src.

    ADWR's packages are kept as loaded; only the time setup (DIS), wells,
    recharge and output control are replaced. Fixed heads and
    evapotranspiration reuse their 2010 data in the added periods.
    Returns notes on any input that could not be placed. recharge_fn(year,
    totals) -> (cell acre feet, notes) and wells_fn(year, totals) -> well rows
    replace the standard rules, for the diagnostic runs (nearfar_attribution).
    save_budget also writes cell by cell flows to budget.cbc (flow_budget_report).
    """
    import flopy

    m = load(src)
    years = list(years)
    n0 = m.dis.nper
    tot = totals_by_year(test_inputs, years, scale)
    rech = {k: m.rch.rech[k].array for k in range(n0)}
    wel = {k: m.wel.stress_period_data[k] for k in range(n0)}
    notes = []
    for i, y in enumerate(years):
        t = held_terms(tot[y])
        r_af, nt = recharge_fn(y, t) if recharge_fn else base.recharge_af(t)
        notes += [f"{y}: {s}" for s in nt]
        rech[n0 + i] = r_af * am.FT3_PER_AF / am.CELL_FT ** 2 / days(y)
        wel[n0 + i] = (wells_fn(y, t) if wells_fn else
                       base.wells({z: v for (z, term), v in t.items() if term == "pumping"}, y))
    d = m.dis
    dis = dict(nlay=d.nlay, nrow=d.nrow, ncol=d.ncol, nper=n0 + len(years), delr=d.delr.array,
               delc=d.delc.array, laycbd=d.laycbd.array, top=d.top.array, botm=d.botm.array,
               perlen=list(d.perlen.array) + [days(y) for y in years],
               nstp=list(d.nstp.array) + [12] * len(years),
               tsmult=list(d.tsmult.array) + [1.0] * len(years),
               steady=list(d.steady.array) + [False] * len(years),
               itmuni=d.itmuni, lenuni=d.lenuni, unitnumber=d.unit_number[0])
    wel_kw = dict(dtype=m.wel.dtype, options=m.wel.options, unitnumber=m.wel.unit_number[0])
    rch_kw = dict(nrchop=m.rch.nrchop, unitnumber=m.rch.unit_number[0])
    for name in ("DIS", "WEL", "RCH", "OC"):
        if m.get_package(name) is not None:
            m.remove_package(name)
    flopy.modflow.ModflowDis(m, **dis)
    cb = CBC_UNIT if save_budget else 0
    flopy.modflow.ModflowWel(m, ipakcb=cb, stress_period_data=wel, **wel_kw)
    flopy.modflow.ModflowRch(m, ipakcb=cb, rech=rech, **rch_kw)
    nstp = m.dis.nstp.array
    save = ["save head"] + (["save budget"] if save_budget else [])
    flopy.modflow.ModflowOc(m, stress_period_data={(k, nstp[k] - 1): list(save)
                                                   for k in range(m.dis.nper)})
    for pk in (m.upw, m.chd, m.evt):
        pk.ipakcb = cb
    m.change_model_ws(str(ws), reset_external=True)
    m.write_input()
    _clean_nam(ws, save_budget)
    return notes


def _clean_nam(ws: Path, save_budget: bool = False):
    nam = Path(ws) / NAM
    keep = [ln for ln in nam.read_text().splitlines()
            if ln.split() and ln.split()[0] in ("LIST", "DIS", "BAS6", "UPW", "WEL", "EVT", "CHD",
                                                "RCH", "NWT", "OC")]
    keep = [ln if not ln.startswith("OC") else "OC 22 " + ln.split()[-1] for ln in keep]
    extra = [f"DATA(BINARY) {CBC_UNIT} budget.cbc REPLACE"] if save_budget else []
    nam.write_text("\n".join(keep + ["DATA(BINARY) 51 heads.hds REPLACE"] + extra) + "\n")


def run(ws: Path) -> None:
    r = subprocess.run([str(EXE), NAM], cwd=ws, capture_output=True, text=True)
    if "Normal termination" not in r.stdout:
        raise RuntimeError(f"MODFLOW failed in {ws}: {r.stdout[-500:]}")


def heads(ws: Path) -> dict[int, np.ndarray]:
    """End of year heads by year, shape (layers, rows, cols)."""
    import flopy

    h = flopy.utils.HeadFile(str(Path(ws) / "heads.hds"))
    kk = h.get_kstpkper()
    out = {}
    for kstp, kper in kk:
        out[am.FIRST_YEAR + kper] = h.get_data(kstpkper=(kstp, kper))
    return out


def top_wet(h: np.ndarray, ibound, botm) -> np.ndarray:
    """Head of the uppermost wet layer per column (nan where none)."""
    wet = am._wet(h, ibound, botm) & (np.abs(h) < 1e20)
    k = np.argmax(wet, axis=0)
    out = np.take_along_axis(h, k[None], 0)[0].astype(float)
    out[~wet.any(axis=0)] = np.nan
    return out


def storage_ft(h0, h1, zone_mask, ibound, top, botm, sy, ss) -> float:
    """Storage change (ft of water over the zone) between two head arrays: Sy x dh
    in the uppermost wet layer at h0, Ss x thickness x dh in the layers beneath."""
    wet = am._wet(h0, ibound, botm) & (np.abs(h0) < 1e20) & (np.abs(h1) < 1e20) & (h1 > -900)
    k_top = np.argmax(wet, axis=0)
    tops = np.concatenate([top[None], botm[:-1]])
    dh = np.where(wet, h1 - h0, 0.0)
    nl = h0.shape[0]
    lay = np.arange(nl)[:, None, None]
    is_top = lay == k_top[None]
    below = lay > k_top[None]
    vol = np.where(is_top, sy * dh, 0.0) + np.where(below, ss * (tops - botm) * dh, 0.0)
    col = vol.sum(axis=0)
    act = (ibound > 0).any(axis=0) & zone_mask
    return float(col[act].sum() / act.sum())
