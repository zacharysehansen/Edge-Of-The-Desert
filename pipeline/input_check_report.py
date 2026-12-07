"""Ticket 20: check the 2011 to 2024 recharge zone inputs against other sources.

Run with  python -m pipeline.input_check_report  (after validation_report,
adwr_model_report and test_years_report)
Writes publication/generated/input_check_cap.csv, input_check_recovery.csv,
input_check_accounting.csv and input_check_numbers.tex. Nothing is refit and
no input is changed; this is a data check that spends none of the test.

Checks
1. ADWR's dashboard terms. ADWR's Credits and Accounting page says the water
   delivered to a facility is verified, physical losses (evaporation,
   transpiration, overflow, outflow) are deducted, a cut to the aquifer
   (usually 5 percent) is deducted, water recovered in the same year is not
   credited, and the rest is posted as credits. Physical recharge in the
   inputs is delivered minus physical losses. The identity
   credits = delivered - losses - cut - annual recovery is checked per year.
2. CAP recharge in Avra Valley (CAVSARP and SAVSARP) in the budget's test
   inputs against CAP's own delivery reports. From 2015 CAP names the facility.
   For 2011 to 2014 CAP lumps the City of Tucson's water, so an upper bound is
   built: Tucson's total, less its groundwater savings farms, plus every other
   storer at the two facilities. The bound still holds Tucson's water at Pima
   Mine Road (river zone) and at its plant.
3. Tucson Water's own Clearwater figures for 2022 (recharged and recovered),
   the one year found with a published volume.
4. Recovery pumping in the recharge zone against ADWR's AMA recovery total and
   Tucson Water's 2022 Clearwater recovery.
5. The overshoot in acre feet: the excess rise in feet times specific yield
   times the recharge zone area, per test year.
"""

from __future__ import annotations

import json
import re
import subprocess

import pandas as pd

from pipeline import ama_supply as a, fetch, recharge as r
from pipeline.paths import GENERATED

# Tucson Water, Water Matters newsletter, March 2024: "In 2022, Tucson Water
# recharged 71,947 acre-feet (AF) of Colorado River water at Clearwater and
# recovered and delivered 70,587 AF to customers."
TW_2022_RECHARGED = 71_947
TW_2022_RECOVERED = 70_587
TEST_YEARS = 14
AVRA = ("CAVSARP", "SAVSARP")
TUCSON_GSF = ("BKW Farms", "Kai Farms")

_ROW = re.compile(r"^\s*(\S.*?)\s{2,}(-?\d[\d,]*(?:\s+-?\d[\d,]*){13,})\s*$")


def cap_lumped_rows(text: str, year: int) -> list[dict]:
    """Every '<name>  12 months  delivered  scheduled' row of a CAP monthly report."""
    rows = []
    for line in text.splitlines():
        m = _ROW.match(line)
        if m:
            name = re.sub(r"\s*\(\d\)\s*$", "", m.group(1)).strip()
            nums = [float(x.replace(",", "")) for x in m.group(2).split()]
            rows.append({"year": year, "name": name, "delivered": nums[12]})
    return rows


def avra_bound_2011_2014(cap_dir) -> pd.DataFrame:
    out = []
    for y in range(2011, 2015):
        pdf = cap_dir / f"monthly_delivery_report_{y}.pdf"
        txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True,
                             text=True, check=True).stdout
        d = pd.DataFrame(cap_lumped_rows(txt, y))
        tucson = d.loc[d.name == "Tucson, City of", "delivered"].sum()
        gsf = d.loc[d.name.isin(TUCSON_GSF), "delivered"].sum()
        others = d.loc[d.name.str.contains("|".join(AVRA)), "delivered"].sum()
        out.append({"year": y, "tucson_total": tucson, "tucson_gsf": gsf,
                    "others_at_avra": others, "cap_avra": tucson - gsf + others})
    return pd.DataFrame(out).set_index("year")


def macros(*names) -> dict:
    out = {}
    for n in names:
        for line in (GENERATED / n).read_text().splitlines():
            m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}", line)
            if m:
                out[m.group(1)] = m.group(2)
    return out


def build():
    st03 = pd.read_csv(GENERATED / "stresses_2011_2024.csv").fillna({"zone": ""})
    ti = pd.read_csv(GENERATED / "budget_inputs_2011_2024.csv", keep_default_na=False)
    rz = lambda df, term: (df[(df.zone == "recharge") & (df.term == term)]  # noqa: E731
                           .groupby("year").af.sum())

    # 2. CAP recharge in Avra Valley
    model_cap = rz(ti, "recharge_facility") - rz(st03, "recharge_usf_effluent_constructed")
    deliv = pd.concat([r.cap_facility_deliveries(fetch.cap_monthly_reports()),
                       r.cap_facility_reports(fetch.cap_facility_reports(), range(2019, 2025))])
    named = deliv[deliv.code.isin(AVRA)].groupby("year").af.sum()
    bound = avra_bound_2011_2014(fetch.cap_monthly_reports(range(2011, 2015)))
    cap = pd.DataFrame({"inputs_af": model_cap,
                        "cap_named_af": named,
                        "cap_upper_bound_af": bound.cap_avra}).loc[2011:2024]
    cap["source"] = ["CAP upper bound" if y < 2015 else "CAP named" for y in cap.index]
    cap["cap_af"] = cap.cap_named_af.fillna(cap.cap_upper_bound_af)
    cap["inputs_minus_cap_af"] = cap.inputs_af - cap.cap_af

    # 1. accounting identity
    dash = r.load_dashboard(fetch.recharge_dashboard())
    u = dash[dash.category == "USF"].pivot_table(index="year", columns="dw_recharge_element",
                                                 values="quantity", aggfunc="sum").fillna(0.0)
    cr = dash[(dash.category == "Credits")
              & (dash.dw_recharge_element == "Long Term Storage Credits USFs")]
    acc = pd.DataFrame({
        "delivered": u["Water Delivered"],
        "losses": u["Evaporation Transpiration Losses"] + u["Other Losses"],
        "cut": u["Cut to Aquifer"], "annual_recovery": u["Annual Recovery"],
        "credits_reported": cr.groupby("year").quantity.sum()}).loc[2011:2019]
    acc["credits_implied"] = acc.delivered - acc.losses - acc.cut - acc.annual_recovery
    acc["gap_pct"] = 100 * (acc.credits_implied / acc.credits_reported - 1)
    acc["physical"] = acc.delivered - acc.losses

    # 4. recovery
    ama = a.sector_pumping(a.load_tucson(fetch.ama_supply_demand()))
    cap_dash = dash[(dash.category == "USF") & (dash.dw_water_type == "CAP")]
    rec = pd.DataFrame({
        "ama_recovery_af": ama.municipal_recovery,
        "inputs_recharge_zone_af": rz(st03, "pumping_municipal_recovery"),
        "inputs_recharge_zone_municipal_af": rz(st03, "pumping_municipal"),
        "dashboard_cap_annual_recovery_af": cap_dash[cap_dash.dw_recharge_element
                                                     == "Annual Recovery"]
        .groupby("year").quantity.sum()}).loc[2011:2024]
    rec["inputs_share"] = rec.inputs_recharge_zone_af / rec.ama_recovery_af
    return cap, acc, rec


def numbers_tex(cap, acc, rec) -> str:
    m = macros("validation_numbers.tex", "adwr_model_numbers.tex", "budget_numbers.tex")
    area = json.loads((GENERATED / "budget_params.json").read_text())["area_acres"]["recharge"]
    sy = pd.read_csv(GENERATED / "specific_yield_by_zone.csv").set_index("zone").loc["recharge"]

    def mac(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}\n"

    out = "% Written by pipeline/input_check_report.py. Do not edit.\n"
    named = cap[cap.source == "CAP named"]
    lumped = cap[cap.source != "CAP named"]
    out += mac("CheckCapNamedMaxGap", f"{named.inputs_minus_cap_af.abs().max():,.0f}")
    out += mac("CheckCapNamedMeanInputs", f"{named.inputs_af.mean():,.0f}")
    out += mac("CheckCapBoundMinBelow", f"{-lumped.inputs_minus_cap_af.max():,.0f}")
    out += mac("CheckCapBoundMaxBelow", f"{-lumped.inputs_minus_cap_af.min():,.0f}")
    out += mac("CheckCapTwentyTwentyTwo", f"{cap.loc[2022, 'cap_af']:,.0f}")
    out += mac("CheckCapInputsTwentyTwentyTwo", f"{cap.loc[2022, 'inputs_af']:,.0f}")
    out += mac("CheckTwRechargedTwentyTwentyTwo", f"{TW_2022_RECHARGED:,}")
    out += mac("CheckTwOtherStorersTwentyTwentyTwo",
               f"{cap.loc[2022, 'cap_af'] - TW_2022_RECHARGED:,.0f}")
    out += mac("CheckAccountingMaxGapPct", f"{acc.gap_pct.abs().max():.1f}")
    out += mac("CheckLossesPct", f"{100 * acc.losses.sum() / acc.delivered.sum():.1f}")
    out += mac("CheckCutPct", f"{100 * acc.cut.sum() / acc.delivered.sum():.1f}")
    out += mac("CheckTwRecoveredTwentyTwentyTwo", f"{TW_2022_RECOVERED:,}")
    r22 = rec.loc[2022]
    out += mac("CheckRecoveryInputsTwentyTwentyTwo", f"{r22.inputs_recharge_zone_af:,.0f}")
    out += mac("CheckRecoveryMunicipalTwentyTwentyTwo",
               f"{r22.inputs_recharge_zone_af + r22.inputs_recharge_zone_municipal_af:,.0f}")
    out += mac("CheckRecoveryTwShareTwentyTwentyTwo",
               f"{100 * TW_2022_RECOVERED / r22.ama_recovery_af:.0f}")
    out += mac("CheckRecoveryInputsSharePct", f"{100 * rec.inputs_share.mean():.0f}")
    out += mac("CheckRecoveryAmaMean", f"{rec.ama_recovery_af.mean():,.0f}")
    out += mac("CheckRecoveryOutsideMean",
               f"{(rec.ama_recovery_af - rec.inputs_recharge_zone_af).mean():,.0f}")
    out += mac("CheckRecoveryInputsMean", f"{rec.inputs_recharge_zone_af.mean():,.0f}")

    def ft(x):
        return float(x.replace("+", ""))

    over_b = ft(m["TestSimTotalRecharge"]) - ft(m["TestObsTotalRecharge"])
    over_a = ft(m["AdwrTestSimTotalRecharge"]) - ft(m["AdwrTestObsTotalRecharge"])
    out += mac("CheckOvershootBudgetFt", f"{over_b:.0f}")
    out += mac("CheckOvershootAdwrFt", f"{over_a:.0f}")
    out += mac("CheckAreaRecharge", f"{area:,.0f}")
    for tag, s in (("Low", sy["p10"]), ("Median", sy["median"]), ("Fit", float(m["SyRechargeFit"]))):
        out += mac(f"CheckSy{tag}", f"{s:.2f}")
        out += mac(f"CheckOvershootAf{tag}",
                   f"{round(min(over_a, over_b) * s * area / TEST_YEARS, -3):,.0f}")
    return out


def main():
    cap, acc, rec = build()
    cap.to_csv(GENERATED / "input_check_cap.csv", float_format="%.0f")
    acc.to_csv(GENERATED / "input_check_accounting.csv", float_format="%.1f")
    rec.to_csv(GENERATED / "input_check_recovery.csv", float_format="%.3f")
    (GENERATED / "input_check_numbers.tex").write_text(numbers_tex(cap, acc, rec))
    pd.set_option("display.width", 200)
    print(cap.round(0), acc.round(1), rec.round(3), sep="\n\n")
    print((GENERATED / "input_check_numbers.tex").read_text())


if __name__ == "__main__":
    main()
