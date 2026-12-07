"""Where pipeline inputs and outputs live."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "v5"
ZONES_FILE = Path(__file__).resolve().parent / "zones.geojson"
GENERATED = ROOT / "publication" / "generated"
FIGURES = ROOT / "publication" / "figures"
