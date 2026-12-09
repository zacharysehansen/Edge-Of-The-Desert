"""CAP shortage path per climate future and the check on 2011 to 2024 (ticket 10).

Run with  python -m pipeline.supply_report  (after climate_futures_report).
Rules fixed before building in the methodology ("CAP shortage, fixed before
building", commit 59fe621).

- Town CAP allocation: the CAP M&I subcontracts held in Pima County, from the
  Final EIS priority shortage allocation model (Appendix C, Table C-19).
- Flow class per future: wet 14-16, middle 12-14, dry 10-12 maf at Lees Ferry
  (preceding three year mean), the drought decade below 10.
- Lower Basin shortage: the class median under the Representative Preferred
  Alternative (Technical Appendix 4, Lower Basin shortage table).
- Town shortage: the Pima County M&I rows of Table C-19, summed and
  interpolated linearly over Lower Basin shortage, zero at zero.
- Check: CAP's reported deliveries to those subcontracts, 2011 to 2024,
  against their allocations.

Writes engine/supply_data.json (read by engine.supply),
publication/generated/supply_path.csv, supply_town_shortage.csv,
supply_deliveries_2011_2024.csv and supply_numbers.tex, and
publication/figures/supply_path.pdf.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import climate_futures as cf  # noqa: E402
from pipeline.paths import FIGURES, GENERATED, RAW, ROOT  # noqa: E402

POST2026 = RAW / "post2026"
TA4_PDF = POST2026 / "FEIS_TA04_WaterDeliveries.pdf"
APPC_PDF = POST2026 / "FEIS_AppC_ShortageAllocation.pdf"
LEES_FERRY = POST2026 / "LFnatFlow1906-2024.2024.9.12.xlsx"
CAP_MONTHLY = RAW / "cap"                                   # 2011 to 2018 (fetch.cap_monthly_reports)
CAP_YTD = ROOT / "data" / "raw" / "cap" / "deliveries"      # 2019 to 2024, ytd_by_contract_type_*.pdf
ENGINE_DATA = ROOT / "engine" / "supply_data.json"

CLASSES = ("> 16", "14-16", "12-14", "10-12", "< 10")
FUTURE_CLASS = {"wet": "14-16", "middle": "12-14", "dry": "10-12"}
DROUGHT_CLASS = "< 10"
CUT_TO_AQUIFER = 0.05
CHECK_YEARS = (2011, 2024)
PIMA_NAMES = r"(Tucson|Oro Valley|Marana|Metro|Vail|Spanish Trail|Green Valley|Community Water|FWID|Flowing Wells|ASARCO)"
NUM = r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?"


def pdf_text(pdf: Path) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "t.txt"
        subprocess.run(["pdftotext", "-layout", str(pdf), str(out)], check=True)
        return out.read_text()


def _table(text: str, name: str, nxt: str) -> str:
    """The text of a table, from its title line to the next table's title line."""
    i = re.search(rf"^\s*{re.escape(name)}\s*$", text, re.M).start()
    return text[i:re.search(rf"^\s*{re.escape(nxt)}\s*$", text[i:], re.M).start() + i]


def _numbers(s: str) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(NUM, s)]


def lower_basin_shortage(ta4: str) -> pd.DataFrame:
    """Representative Preferred rows of the Lower Basin shortage table (maf)."""
    block = _table(ta4, "Table TA 4-10", "Table TA 4-11")
    rows = []
    for line in block.splitlines():
        m = re.match(r"\s*Representative Preferred\s+(> 16|14-16|12-14|10-12|< 10)\s+(.*)", line)
        if m:
            v = _numbers(m.group(2))
            rows.append(dict(flow_class=m.group(1), max=v[0], p90=v[1], p75=v[2], median=v[3],
                             p25=v[4], p10=v[5], min=v[6]))
    t = pd.DataFrame(rows)
    assert list(t.flow_class) == list(CLASSES), t
    return t


def town_shortage_table(appc: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pima County CAP M&I rows of the priority model's domestic summary (Table C-19)."""
    block = _table(appc, "Table C-19", "Table C-20")
    head = next(l for l in block.splitlines() if "600,000" in l and "5,000,000" in l)
    levels = np.array(_numbers(head)) / 1e6
    rows = []
    for line in block.splitlines():
        if "CAP M&I" in line and "Pima County" in line:
            name = line.split("CAP M&I", 1)[1].split("Pima County")[0].strip()
            v = _numbers(line.split("Pima County", 1)[1])
            rows.append([name] + v + [v[-1]] * (len(levels) - len(v)))
    t = pd.DataFrame(rows, columns=["subcontract"] + list(levels))
    alloc = t.iloc[:, -1]
    assert (t.iloc[:, 1:].diff(axis=1).fillna(0) >= -0.5).all().all(), "shortage must grow"
    total = pd.DataFrame({"lower_basin_shortage_maf": np.r_[0.0, levels],
                          "town_shortage_af": np.r_[0.0, t.iloc[:, 1:].sum().values]})
    return t.assign(allocation_af=alloc), total


def lees_ferry() -> pd.Series:
    v = pd.read_excel(LEES_FERRY, sheet_name="Water Year", header=None).iloc[3:, :2]
    v.columns = ["wy", "af"]
    v = v[pd.to_numeric(v.wy, errors="coerce").notna()].astype(float)
    return v.set_index(v.wy.astype(int)).af / 1e6


def cap_deliveries(years=range(CHECK_YEARS[0], CHECK_YEARS[1] + 1)) -> pd.DataFrame:
    """Delivered acre feet to the Pima County M&I subcontracts per year and name."""
    rows = []
    for y in years:
        ytd = y >= 2019
        pdf = CAP_YTD / f"ytd_by_contract_type_{y}.pdf" if ytd else CAP_MONTHLY / f"monthly_delivery_report_{y}.pdf"
        for line in pdf_text(pdf).splitlines():
            m = re.match(rf"\s*{PIMA_NAMES}", line)
            if not m:
                continue
            v = _numbers(line[m.end():].split("@")[-1] if "@" in line else line[m.end():])
            if len(v) < 3:
                continue
            # year to date reports end in delivered, scheduled, difference;
            # monthly reports in delivered to date, annual schedule
            rows.append(dict(year=y, name=m.group(1), delivered_af=v[-3] if ytd else v[-2]))
    return pd.DataFrame(rows).groupby(["year", "name"], as_index=False).delivered_af.sum()


def main():
    ta4, appc = pdf_text(TA4_PDF), pdf_text(APPC_PDF)
    lb = lower_basin_shortage(ta4)
    subs, town = town_shortage_table(appc)
    allocation = float(subs.allocation_af.sum())
    lf = lees_ferry()
    lb_med = lb.set_index("flow_class")["median"]

    def town_cap(cls):
        short = float(np.interp(lb_med[cls], town.lower_basin_shortage_maf, town.town_shortage_af))
        return allocation - short, short

    path = []
    for fut, cls in FUTURE_CLASS.items():
        for drought in ("off", "on"):
            for y in range(2026, 2101):
                c = DROUGHT_CLASS if drought == "on" and cf.DROUGHT_YEARS[0] <= y <= cf.DROUGHT_YEARS[1] else cls
                cap, short = town_cap(c)
                path.append(dict(future=fut, drought=drought, year=y, flow_class=c,
                                 lower_basin_shortage_maf=lb_med[c], town_shortage_af=short,
                                 town_cap_af=cap))
    path = pd.DataFrame(path)

    dl = cap_deliveries()
    per_year = dl.groupby("year").delivered_af.sum()
    tucson = dl[dl.name == "Tucson"].set_index("year").delivered_af

    data = {"source": "pipeline/supply_report.py; Final EIS Appendix C Table C-19 and TA 4",
            "allocation_af": allocation,
            "cut_to_aquifer": CUT_TO_AQUIFER,
            "future_class": FUTURE_CLASS, "drought_class": DROUGHT_CLASS,
            "drought_years": list(cf.DROUGHT_YEARS),
            "lower_basin_shortage_maf": {k: float(v) for k, v in lb_med.items()},
            "town_shortage_table": {"lower_basin_shortage_maf": town.lower_basin_shortage_maf.tolist(),
                                    "town_shortage_af": town.town_shortage_af.tolist()}}
    ENGINE_DATA.write_text(json.dumps(data, indent=1) + "\n")
    path.to_csv(GENERATED / "supply_path.csv", index=False, float_format="%.3f")
    town.to_csv(GENERATED / "supply_town_shortage.csv", index=False, float_format="%.3f")
    dl.pivot(index="year", columns="name", values="delivered_af").fillna(0).assign(
        total=per_year).to_csv(GENERATED / "supply_deliveries_2011_2024.csv", float_format="%.0f")

    def mac(n, v):
        return f"\\newcommand{{\\Sup{n}}}{{{v}}}\n"

    tag = {"> 16": "AboveSixteen", "14-16": "FourteenSixteen", "12-14": "TwelveFourteen",
           "10-12": "TenTwelve", "< 10": "BelowTen"}
    o = "% Written by pipeline/supply_report.py. Do not edit.\n"
    o += mac("Allocation", f"{allocation:,.0f}")
    o += mac("Subcontracts", len(subs))
    o += mac("TucsonAllocation", f"{subs.set_index('subcontract').loc['Tucson', 'allocation_af']:,.0f}")
    o += mac("LeesFerryLong", f"{lf.loc[1906:2024].mean():.1f}")
    o += mac("LeesFerryRecent", f"{lf.loc[2000:2024].mean():.1f}")
    for c, t in tag.items():
        cap, short = town_cap(c)
        o += mac(f"Lb{t}", f"{lb_med[c]:.1f}")
        o += mac(f"Town{t}", f"{cap:,.0f}")
        o += mac(f"TownPct{t}", f"{100 * cap / allocation:.0f}")
    full = per_year[per_year.index < 2022]
    o += mac("CheckFullMin", f"{full.min():,.0f}")
    o += mac("CheckFullMax", f"{full.max():,.0f}")
    o += mac("CheckFullMinPct", f"{100 * full.min() / allocation:.0f}")
    o += mac("CheckFullMaxPct", f"{100 * full.max() / allocation:.0f}")
    for y in (2022, 2023, 2024):
        w = {2022: "TwentyTwo", 2023: "TwentyThree", 2024: "TwentyFour"}[y]
        o += mac(f"Check{w}", f"{per_year.loc[y]:,.0f}")
        o += mac(f"Check{w}Pct", f"{100 * per_year.loc[y] / allocation:.0f}")
        o += mac(f"CheckTucson{w}", f"{tucson.loc[y]:,.0f}")
    (GENERATED / "supply_numbers.tex").write_text(o)
    figure(path, per_year, allocation, FIGURES / "supply_path.pdf")

    pd.set_option("display.width", 200)
    print(lb.to_string())
    print(subs.to_string())
    print(town.to_string())
    print(dl.pivot(index="year", columns="name", values="delivered_af").fillna(0).assign(total=per_year).to_string())
    print(o)


def figure(path, per_year, allocation, out):
    col = {"wet": "#257de0", "middle": "#2a9d6e", "dry": "#f47230"}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(per_year.index, per_year.values / 1000, color="#191919", lw=2, label="Reported deliveries")
    for fut in ("wet", "middle", "dry"):
        for drought, ls in (("off", "-"), ("on", (0, (2, 2)))):
            p = path[(path.future == fut) & (path.drought == drought)]
            ax.plot(p.year, p.town_cap_af / 1000, color=col[fut], lw=1.8, ls=ls,
                    label=f"{fut.capitalize()} future" + (", drought switch on" if drought == "on" else ""))
    ax.axhline(allocation / 1000, color="#9a9a9a", lw=1, ls=(0, (1, 2)))
    ax.text(2011, allocation / 1000, " allocation", va="bottom", fontsize=7, color="#666666")
    ax.set_ylabel("CAP water to the town (thousand acre feet)", fontsize=9, color="#191919")
    ax.set_ylim(0, None)
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors="#666666", labelsize=8)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
