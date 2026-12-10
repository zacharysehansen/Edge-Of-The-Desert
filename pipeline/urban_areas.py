"""The six cities' 2020 Census urban areas (TIGER/Line 2023 UAC20).

Each city is the urban area named for it. Phoenix is Phoenix--Mesa--Scottsdale;
the separate Phoenix West--Goodyear--Avondale area is left out. Outlines are
simplified by 0.0003 degrees (about 30 m, one Landsat pixel) so they can be sent
to Earth Engine. Writes data/raw/v5/census_ua/urban_areas.geojson.

Download first:
https://www2.census.gov/geo/tiger/TIGER2023/UAC/tl_2023_us_uac20.zip
"""
import json
import zipfile
from pathlib import Path

from osgeo import ogr

ogr.UseExceptions()

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data" / "raw" / "v5" / "census_ua"
OUT = DIR / "urban_areas.geojson"

UACE = {
    "Tucson": "88732",
    "Phoenix": "69184",
    "Las Vegas": "47995",
    "Albuquerque": "01171",
    "El Paso": "27253",
    "Las Cruces": "47935",
}
SIMPLIFY_DEG = 0.0003


def build():
    shp = DIR / "tl_2023_us_uac20.shp"
    if not shp.exists():
        zipfile.ZipFile(DIR / "tl_2023_us_uac20.zip").extractall(DIR)
    by_code = {v: k for k, v in UACE.items()}
    feats = []
    ds = ogr.Open(str(shp))
    layer = ds.GetLayer()
    for f in layer:
        code = f.GetField("UACE20")
        if code not in by_code:
            continue
        geom = f.GetGeometryRef().SimplifyPreserveTopology(SIMPLIFY_DEG)
        feats.append({"type": "Feature",
                      "properties": {"city": by_code[code], "uace": code,
                                     "name": f.GetField("NAME20"),
                                     "aland_m2": f.GetField("ALAND20")},
                      "geometry": json.loads(geom.ExportToJson())})
    assert len(feats) == len(UACE), [f["properties"]["city"] for f in feats]
    OUT.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return OUT


def load():
    if not OUT.exists():
        build()
    return json.loads(OUT.read_text())


if __name__ == "__main__":
    print(build())
