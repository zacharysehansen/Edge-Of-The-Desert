"""Everything the exhibit engine needs for the groundwater outputs (ticket 11).

Run with  python -m pipeline.engine_data_report  (after revision7_report,
supply_report and climate_futures_report). Rules fixed before building in
the methodology ("First full run, fixed before building", commit 960cb2a).

- Stand in: the two zone budget (pipeline/budget2.py, adopted 2026-12-16),
  Avra Valley and the city (urban and river zones merged), its state at the
  end of 2024 from running 1940 to 2024 on the twelfth revision's inputs
  (ADWR's Clearwater records and Tucson Water's groundwater by well), and its mean simulated level over 2020 to 2024
  (the reference for depth to water). Inputs stay in three zones; the urban
  and river columns are summed before the budget runs.
- Recovery: each zone's share of 2020 to 2024 recovery pumping in the tenth's
  inputs. A change in the town's recovered CAP changes recovery pumping in
  each zone in that share (replaces the amendment of 2026-12-09 that moved all
  recovery pumping to the recharge zone).
- Business as usual per zone: mean inputs of 2020 to 2024, with channel
  recharge from the rain submodel per climate run and year.
- Supply rule base: the town's 2020 to 2024 municipal demand and reclaimed
  water (ADWR supply and demand data), CAP deliveries to its subcontracts.
- Shares: municipal pumping outside recovery wells (urban, river) and
  agricultural pumping (all zones) over 2020 to 2024.
- Depth reference: median depth to water of each zone's measured wells over
  2020 to 2024.

Writes engine/groundwater_data.json and publication/generated/engine_data_numbers.tex.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline import ama_supply as ama, budget as B, budget_inputs as bi, diagnosis_report as dr
from pipeline import fetch, revision4_report as r4, validation as V
from pipeline.paths import GENERATED, ROOT

BASE_YEARS = (2020, 2024)
ENGINE_DATA = ROOT / "engine" / "groundwater_data.json"
AF_PER_MGD = 1e6 * 365.25 / 325851.43
PERMITTED_AVRA = {"CAVSARP FULL SCALE USF": None, "SOUTHERN AVRA VALLEY STORAGE AND RECOVERY (SAVSRP)": None}
SAME_FT = 1.0


def municipal_base(csv) -> dict:
    d = pd.read_csv(csv, encoding="utf-8-sig")
    t = d[(d.AMA == "TUCSON AMA") & (d.SECTOR == "Municipal") & (d.CATEGORY == "Supply")
          & d.YEAR.between(*BASE_YEARS)]
    by = t.pivot_table(index="YEAR", columns="BUDGET ELEMENT", values="QUANTITY", aggfunc="sum").fillna(0)
    demand = by.sum(axis=1)
    reclaimed = by[["Effluent", "Recovered Effluent"]].sum(axis=1)
    cap_used = by[["CAP", "Recovered CAP"]].sum(axis=1)
    # amendment (2026-12-09): differences are taken from the town's actual
    # supply in 2020 to 2024, which recovered less CAP water than it received
    return {"demand_af": float(demand.mean()), "reclaimed_af": float(reclaimed.mean()),
            "cap_used_af": float(cap_used.mean()),
            "groundwater_af": float((demand - reclaimed - cap_used).mean())}


def cap_recharge(st: pd.DataFrame) -> list[float]:
    """Mean CAP recharge at constructed facilities per zone, 2020 to 2024; fails on a missing zone or a negative."""
    c = st.loc["recharge_usf_cap_constructed"].reindex(B.ZONES).fillna(0.0)
    if c.sum() <= 0 or (c < 0).any() or c["recharge"] <= 0:
        raise ValueError(f"CAP recharge by zone is empty or invalid: {c.to_dict()}")
    return c.tolist()


def permitted_avra() -> float:
    d = json.loads(fetch.RAW.joinpath("adwr_usf_tucson.geojson").read_text())
    vol = {}
    for f in d["features"]:
        p = f["properties"]
        if p["NAME"] in PERMITTED_AVRA:
            vol[p["NAME"]] = float(p["PERMITTED_VOLUME"])
    assert set(vol) == set(PERMITTED_AVRA), vol
    return sum(vol.values())


def main():
    x = r4.build()
    b, full = x["b"], x["inputs"]
    # tenth revision (2026-12-16): the run to 2024 and the base terms use the
    # test years' inputs with ADWR's CAVSARP and SAVSARP records
    from pipeline import budget2 as b2, revision10_report as r10, revision12_report as r12
    full, change = r10.corrected(full, r10.clearwater())
    # twelfth revision (2026-12-23): Tucson Water's groundwater placed by its well records
    full, muni = r12.corrected(full, r12.by_zone())
    # stand in from 2026-12-16: the two zone budget (recharge, city = urban + river)
    f2 = b2.fit()
    run = b2.run(f2["area"], f2["p"], b2.merge(V.net_matrix(full, f2["years"])), f2["years"])
    H = pd.DataFrame(run["H"], index=run["years"], columns=b2.ZONES)
    h_end, h_ref = H.loc[2024], H.loc[BASE_YEARS[0]:BASE_YEARS[1]].mean()

    base = full[full.year.between(*BASE_YEARS) & full.zone.isin(B.ZONES)]
    terms = base.groupby(["zone", "term"]).af.sum().unstack(fill_value=0.0) / (BASE_YEARS[1] - BASE_YEARS[0] + 1)
    terms = terms.reindex(B.ZONES).fillna(0.0)

    clim = pd.read_csv(GENERATED / "climate_futures.csv")
    channel = {}
    for (fut, dr_, run_id), c in clim.groupby(["future", "drought", "run"]):
        pr = bi.predict_natural(b["nat_fit"], c)
        tab = pr.pivot(index="year", columns="zone", values="af").reindex(columns=B.ZONES)
        channel.setdefault(f"{fut}|{dr_}", {})[run_id] = tab.values.tolist()
    years = sorted(clim.model_year.unique())
    rep = clim[clim.representative].groupby("future").run.first().to_dict()

    st = pd.read_csv(GENERATED / "stresses_2011_2024.csv")
    st = st[st.year.between(*BASE_YEARS)].groupby(["term", "zone"]).af.mean().unstack().reindex(columns=B.ZONES).fillna(0)
    town = muni.loc[BASE_YEARS[0]:BASE_YEARS[1], ["new_urban", "new_river"]].mean()
    town.index = ["urban", "river"]
    # recovery pumping per zone in the tenth revision's inputs: Tucson Water's
    # Clearwater recovery in the recharge zone (ADWR's records), the rest of the
    # AMA's recovery in the urban and river zones in the stresses' ratio
    recovery = st.loc["pumping_municipal_recovery"].copy()
    d = change.loc[BASE_YEARS[0]:BASE_YEARS[1], "recovery_change_af"].mean()
    ur = recovery[["urban", "river"]]
    recovery["recharge"] += d
    recovery[["urban", "river"]] = ur - d * ur / ur.sum()
    # irrigation levers retire farms and golf turf; ADWR counts turf facilities
    # in the industrial sector, so they act on agricultural plus industrial pumping
    ag = st.loc["pumping_agriculture"] + st.loc["pumping_industrial_other"]
    deliv = pd.read_csv(GENERATED / "supply_deliveries_2011_2024.csv").set_index("year").total
    mb = municipal_base(fetch.RAW / "adwr_ama_supply_demand.csv")

    wells, _ = dr.well_table()
    w = wells[wells.in_grid & wells.year.between(*BASE_YEARS) & wells.zone.isin(B.ZONES)]
    dtw = w.groupby("zone").dtw_ft.median().reindex(B.ZONES)

    data = {
        "source": "pipeline/engine_data_report.py",
        "zones": B.ZONES,
        "budget": {"zones": b2.ZONES, "links": [list(l) for l in b2.LINKS],
                   "params": dict(zip(b2.NAMES, f2["p"].tolist())), "area_acres": f2["area"].tolist(),
                   "zone_of": b2.CITY_OF, "source": "pipeline/budget2.py, rule pipeline/two_zone_check.py"},
        "h_end_2024": h_end.tolist(), "h_ref": h_ref.tolist(),
        "dtw_ref_ft": dtw.tolist(),
        "base_years": list(BASE_YEARS),
        "base_terms_af": {t: terms[t].tolist() for t in terms.columns if t != "recharge_channel"},
        "recovery_af": recovery.reindex(B.ZONES).tolist(),
        "recovery_share": (recovery.reindex(B.ZONES) / recovery.reindex(B.ZONES).sum()).tolist(),
        "base_channel_af": terms["recharge_channel"].tolist(),
        "years": [int(y) for y in years],
        "channel_af": channel,
        "representative_run": rep,
        "town": {"demand_af": mb["demand_af"], "reclaimed_af": mb["reclaimed_af"],
                 "cap_used_af": mb["cap_used_af"], "groundwater_af": mb["groundwater_af"],
                 "cap_delivered_af": float(deliv.loc[BASE_YEARS[0]:BASE_YEARS[1]].mean()),
                 "well_share": {"urban": float(town.urban / town.sum()), "river": float(town.river / town.sum())},
                 "wells_af": {"urban": float(town.urban), "river": float(town.river)}},
        "ag_share": (ag / ag.sum()).tolist(),
        "irrigation_af": ag.tolist(),
        "af_per_mgd": AF_PER_MGD,
        "avra_permitted_af": permitted_avra(),
        # CAP recharged per zone over 2020 to 2024: a change in CAP delivered changes each zone's CAP
        # recharge in proportion (rule 2026-12-22; was all in the recharge zone)
        "cap_recharge_af": cap_recharge(st),
        "same_ft": SAME_FT,
    }
    ENGINE_DATA.write_text(json.dumps(data) + "\n")

    def mac(n, v):
        return f"\\newcommand{{\\Eng{n}}}{{{v}}}\n"

    o = "% Written by pipeline/engine_data_report.py. Do not edit.\n"
    o += mac("Demand", f"{mb['demand_af']:,.0f}")
    o += mac("Reclaimed", f"{mb['reclaimed_af']:,.0f}")
    o += mac("CapUsed", f"{mb['cap_used_af']:,.0f}")
    o += mac("Groundwater", f"{mb['groundwater_af']:,.0f}")
    o += mac("CapBase", f"{data['town']['cap_delivered_af']:,.0f}")
    o += mac("AvraPermitted", f"{data['avra_permitted_af']:,.0f}")
    o += mac("UrbanWellShare", f"{100 * data['town']['well_share']['urban']:.0f}")
    o += mac("RecoveryAvra", f"{recovery.recharge:,.0f}")
    o += mac("RecoveryAll", f"{recovery.sum():,.0f}")
    o += mac("RecoveryUrban", f"{recovery.urban:,.0f}")
    o += mac("RecoveryRiver", f"{recovery.river:,.0f}")
    for i, z in enumerate(B.ZONES):
        o += mac(f"Dtw{z.capitalize()}", f"{dtw[z]:.0f}")
    (GENERATED / "engine_data_numbers.tex").write_text(o)
    print(json.dumps({k: v for k, v in data.items() if k not in ("channel_af",)}, indent=1)[:3000])
    print(o)


if __name__ == "__main__":
    main()
