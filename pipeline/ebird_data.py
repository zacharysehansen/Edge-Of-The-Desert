"""Reduce the six eBird Basic Dataset county downloads to checklist and count tables.

The EBD zips (release EBD_relOct-2026, January 2002 to December 2024, one per
county) are read straight from ~/Downloads without unpacking. Each observation
row carries its checklist's sampling fields, so the checklist table is rebuilt
from the observation file for every county (only Pima came with the separate
sampling file; a checklist that reported no species at all is lost, and
`check_pima` counts how many).

Kept: per species counts of eBird's EXOTIC CODE (blank native, N naturalized,
P provisional, X escapee) per county; checklist id, county, locality id and type, latitude, longitude, date,
start time, protocol, duration, distance, area, number of observers, the
complete checklist flag, group id, and per species counts. Dropped: observer
ids, comments, breeding and behavior codes. Shared checklists (same GROUP
IDENTIFIER) are reduced to one, the first in sort order of checklist id.
Only CATEGORY species and issf (rolled up to species) are kept; spuh, slash,
hybrid and domestic records are dropped. Only APPROVED records are kept.

The eBird terms of use forbid redistributing the original data; outputs stay
under data/raw (git ignored). Run with ``python -I pipeline/ebird_data.py``.
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "v5" / "ebird"
DOWNLOADS = Path.home() / "Downloads"

COUNTIES = {
    "US-AZ-019": "Tucson",
    "US-AZ-013": "Phoenix",
    "US-NV-003": "Las Vegas",
    "US-NM-001": "Albuquerque",
    "US-TX-141": "El Paso",
    "US-NM-013": "Las Cruces",
}

COLS = {
    "CATEGORY": "category",
    "SCIENTIFIC NAME": "species",
    "EXOTIC CODE": "exotic",
    "OBSERVATION COUNT": "count",
    "COUNTY CODE": "county",
    "LOCALITY ID": "locality",
    "LOCALITY TYPE": "locality_type",
    "LATITUDE": "lat",
    "LONGITUDE": "lon",
    "OBSERVATION DATE": "date",
    "TIME OBSERVATIONS STARTED": "time",
    "SAMPLING EVENT IDENTIFIER": "checklist",
    "PROTOCOL CODE": "protocol",
    "DURATION MINUTES": "duration_min",
    "EFFORT DISTANCE KM": "distance_km",
    "EFFORT AREA HA": "area_ha",
    "NUMBER OBSERVERS": "observers",
    "ALL SPECIES REPORTED": "complete",
    "GROUP IDENTIFIER": "group",
    "APPROVED": "approved",
}
CHECKLIST_COLS = ["checklist", "county", "locality", "locality_type", "lat", "lon",
                  "date", "time", "protocol", "duration_min", "distance_km",
                  "area_ha", "observers", "complete", "group"]
SPECIES_LEVEL = {"species", "issf"}


def zip_for(code):
    hits = sorted(DOWNLOADS.glob(f"ebd_{code}_200201_202412*_relOct-2026.zip"))
    if len(hits) != 1:
        raise SystemExit(f"expected one zip for {code}, found {hits}")
    return hits[0]


def member(zf, sampling=False):
    names = [n for n in zf.namelist() if n.startswith("ebd_") and n.endswith(".txt")]
    names = [n for n in names if n.endswith("_sampling.txt") == sampling]
    if len(names) != 1:
        raise SystemExit(f"expected one {'sampling' if sampling else 'observation'} file, found {names}")
    return names[0]


def reduce_county(code):
    zf = zipfile.ZipFile(zip_for(code))
    checklists, counts, exotic = [], [], []
    n_rows = n_kept = 0
    with zf.open(member(zf)) as fh:
        reader = pd.read_csv(fh, sep="\t", usecols=list(COLS), dtype=str,
                             quoting=3, chunksize=500_000, na_filter=False)
        for chunk in reader:
            chunk = chunk.rename(columns=COLS)
            n_rows += len(chunk)
            chunk = chunk[(chunk["approved"] == "1") & chunk["category"].isin(SPECIES_LEVEL)]
            n_kept += len(chunk)
            checklists.append(chunk[CHECKLIST_COLS].drop_duplicates("checklist"))
            counts.append(chunk[["checklist", "species", "count"]])
            exotic.append(chunk.groupby(["species", "exotic"]).size())
    ck = pd.concat(checklists).drop_duplicates("checklist")
    ct = pd.concat(counts)

    # One checklist per shared group: keep the smallest checklist id.
    ck["num"] = ck["checklist"].str.lstrip("S").astype(np.int64)
    ck = ck.sort_values("num")
    grouped = ck["group"] != ""
    keep = pd.concat([ck[~grouped], ck[grouped].drop_duplicates("group")])
    n_shared = len(ck) - len(keep)
    ck = keep.sort_values("num").drop(columns="num").reset_index(drop=True)
    ct = ct[ct["checklist"].isin(ck["checklist"])]

    # issf rows roll up to species: sum counts, X (present, not counted) wins.
    ct = ct.assign(x=ct["count"] == "X",
                   n=pd.to_numeric(ct["count"].where(ct["count"] != "X"), errors="coerce"))
    ct = ct.groupby(["checklist", "species"], as_index=False).agg(n=("n", "sum"), x=("x", "any"))
    ct["count"] = ct["n"].where(~ct["x"]).astype("float32")
    ct = ct.drop(columns=["n", "x"])

    for c in ("lat", "lon", "duration_min", "distance_km", "area_ha", "observers"):
        ck[c] = pd.to_numeric(ck[c].replace("", np.nan), errors="coerce")
    ck["complete"] = ck["complete"] == "1"
    ck["date"] = pd.to_datetime(ck["date"])
    ck["city"] = COUNTIES[code]
    ck = ck.drop(columns="group")

    ck.to_csv(OUT / f"checklists_{code}.csv.gz", index=False)
    ct.to_csv(OUT / f"counts_{code}.csv.gz", index=False)
    ex = pd.concat(exotic).groupby(level=[0, 1]).sum().unstack(fill_value=0)
    ex.columns = [f"n_{c or 'native'}" for c in ex.columns]
    ex.reset_index().to_csv(OUT / f"exotic_{code}.csv", index=False)
    return {"county": code, "city": COUNTIES[code], "rows": n_rows, "rows_kept": n_kept,
            "checklists": len(ck), "shared_dropped": n_shared, "counts": len(ct),
            "species": ct["species"].nunique()}


def check_pima():
    """How many Pima checklists in the sampling file have no observation rows."""
    zf = zipfile.ZipFile(zip_for("US-AZ-019"))
    with zf.open(member(zf, sampling=True)) as fh:
        s = pd.read_csv(fh, sep="\t", usecols=["SAMPLING EVENT IDENTIFIER", "GROUP IDENTIFIER"],
                        dtype=str, quoting=3, na_filter=False)
    ids = set(pd.read_csv(OUT / "checklists_US-AZ-019.csv.gz", usecols=["checklist"])["checklist"])
    solo = s[s["GROUP IDENTIFIER"] == ""]["SAMPLING EVENT IDENTIFIER"]
    missing = (~solo.isin(ids)).sum()
    return {"sampling_events": len(s), "ungrouped": len(solo), "ungrouped_missing": int(missing)}


def main(codes):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for code in codes:
        r = reduce_county(code)
        print(r, flush=True)
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "reduce_summary.csv", index=False)
    if "US-AZ-019" in codes:
        print("pima sampling check", check_pima(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(COUNTIES))
