"""Does home water use predict treated wastewater? Fitted on 2003 to 2013, checked on 2014 to 2024.

Rule: wastewater at the two large plants = county people x home use per person x one share.
No pass mark was written before this test was first run. It is compared with a fixed amount per person.
Run from the repo root: python -m rule_tests.wastewater
"""
import re
from pathlib import Path

import pandas as pd

GALLONS = 325_851
REPORT = "data/raw/v5/wastewater/pima_county_effluent_report_2024.txt"


def plant_flows() -> pd.Series:
    """The report's second yearly table: the last column is the total of the two large plants, acre feet."""
    blocks, block = [], {}
    for line in Path(REPORT).read_text().splitlines():
        m = re.match(r"\s*(20\d\d)\s+([\d,.]+(?:\s+[\d,.]+)+)\s*$", line)
        if not m:
            continue
        year = int(m[1])
        if block and year != max(block) + 1:
            blocks.append(block)
            block = {}
        block[year] = float(m[2].split()[-1].replace(",", ""))
    blocks = [b for b in [*blocks, block] if len(b) >= 18]
    return pd.Series(blocks[1])


def main() -> None:
    people = pd.read_csv("data/raw/v5/wastewater/AZPIMA9POP.csv")
    people = pd.Series(people.iloc[:, 1].values * 1000, people.iloc[:, 0].str[:4].astype(int))
    d = pd.read_csv("data/raw/v5/adwr_ama_supply_demand.csv", encoding="utf-8-sig")
    d = d[(d.AMA == "TUCSON AMA") & (d.SECTOR == "Municipal")]

    def total(category: str, element: str) -> pd.Series:
        return d[(d.CATEGORY == category) & (d["BUDGET ELEMENT"] == element)].groupby("YEAR").QUANTITY.sum()
    home = (total("Demand", "Large Provider Residential Deliveries") * GALLONS / 365.25
            / total("Population", "Large Municipal Provider Population"))
    t = pd.DataFrame({"plants": plant_flows(), "people": people, "home": home}).loc[2003:2024]
    print("years", len(t), "blank", int(t.isna().sum().sum()), "repeated", int(t.index.duplicated().sum()))
    if len(t) != 22 or t.isna().any().any() or (t <= 0).any().any():
        raise ValueError("a year is missing, blank or impossible")
    t["home_total"] = t.people * t.home * 365.25 / GALLONS
    early, late = t.loc[:2013], t.loc[2014:]
    share = (early.plants / early.home_total).mean()
    each = (early.plants / early.people).mean()
    miss = (share * late.home_total / late.plants - 1) * 100
    fixed = (each * late.people / late.plants - 1) * 100
    print(f"share {share:.3f}, yearly error {miss.min():+.0f} to {miss.max():+.0f} percent, average {miss.mean():+.1f}")
    print(f"fixed amount per person instead: {fixed.min():+.0f} to {fixed.max():+.0f} percent, average {fixed.mean():+.1f}")


if __name__ == "__main__":
    main()
