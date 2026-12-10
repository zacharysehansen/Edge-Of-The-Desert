"""River and fish (ticket 16): the build check fixed in the methodology and the model's basic properties."""

import numpy as np
import pytest

from engine import groundwater, river
from engine.scenarios import CLIMATE_FUTURES

SETTINGS = [(f, dr) for f in CLIMATE_FUTURES for dr in (False, True)]


def test_todays_release_gives_todays_miles():
    d = river.load()
    t = river.town(1.0, 0.0)
    assert t["miles"] == pytest.approx(sum(r["miles0"] for r in d["reaches"].values()))
    assert t["recharge_change_af"] == pytest.approx(0.0)


@pytest.mark.parametrize("ratio", [0.2, 0.6, 1.0, 1.5])
def test_more_release_never_shortens_river_or_fish(ratio):
    lo, hi = river.town(ratio, 0.0), river.town(ratio * 1.1, 500.0)
    assert hi["miles"] >= lo["miles"]
    assert hi["fish_miles"] >= lo["fish_miles"]


def test_reaches_never_longer_than_their_length():
    d = river.load()
    t = river.town(10.0, 1e6)
    for k, r in d["reaches"].items():
        assert t["reach_miles"][k] == pytest.approx(r["length_miles"])
    assert sum(t["condition_miles"].values()) == pytest.approx(sum(r["length_miles"] for r in d["reaches"].values()))


@pytest.mark.parametrize("future,drought", SETTINGS)
def test_w2_lengthens_river_in_every_setting(future, drought):
    run = groundwater.load()["representative_run"][future]
    bau = groundwater.inputs([], future, drought, run)["accounts"]
    w2 = groundwater.inputs(["W-2"], future, drought, run)["accounts"]
    assert (w2["river_miles"][1:] >= bau["river_miles"][1:] - 1e-9).all()
    assert w2["river_miles"][-1] > bau["river_miles"][-1]
    assert np.allclose(w2["fish_miles"], w2["river_miles"])
