import numpy as np
import pandas as pd

from pipeline import climate_futures as cf


def _frame(runs, zones, years, base=100.0):
    rows = []
    for i, r in enumerate(runs):
        for z in zones:
            for y in years:
                rows.append({"run": r, "zone": z, "model_year": y,
                             "winter_ppt": base + i + (y - years[0]) * 0.1,
                             "summer_ppt": 2 * base + i, "winter_tmax": 20.0 + i,
                             "summer_tmax": 35.0 + i, "winter_tmean": 12.0, "summer_tmean": 27.0})
    return pd.DataFrame(rows)


def test_correction_matches_prism_baseline():
    runs = _frame(["a", "b"], ["urban"], range(1980, 2031))
    prism = _frame(["obs"], ["urban"], range(1896, 2025), base=150.0).drop(columns="run")
    out, _ = cf.correct(runs, prism)
    b = out[out.model_year.between(*cf.BASELINE)].groupby("run").mean(numeric_only=True)
    p = prism[prism.model_year.between(*cf.BASELINE)].mean(numeric_only=True)
    for v in (*cf.PPT, *cf.TEMP):
        assert np.allclose(b[v], p[v])


def test_positions_for_27_runs():
    assert [cf.position(p, 27) for p in (10, 50, 90)] == [3, 13, 23]  # 4th, 14th, 24th
    assert [cf.position(p, 24) for p in (10, 50, 90)] == [2, 12, 21]  # 3rd, 13th, 22nd


def test_rank_picks_five_runs_per_future():
    runs = _frame([f"r{i:02d}" for i in range(27)], ["urban", "river"], range(2050, 2101))
    r = cf.rank(runs, {"urban": 1.0, "river": 1.0})
    assert (r.groupby("future").size().drop("") == 5).all()
    assert r[r.representative].run.tolist() == ["r03", "r13", "r23"]


def test_drought_replays_ratio_and_keeps_temperature():
    runs = _frame(["a"], ["urban"], range(2026, 2101))
    prism = _frame(["obs"], ["urban"], range(1896, 2025)).drop(columns="run")
    prism.loc[prism.model_year.between(1947, 1956), "winter_ppt"] *= 0.5
    out = cf.drought(runs, prism, (1947, 1956))
    d = out[out.model_year.between(*cf.DROUGHT_YEARS)]
    own = runs.winter_ppt.mean()
    lt = prism.winter_ppt.mean()
    obs = prism[prism.model_year.between(1947, 1956)].winter_ppt.values
    assert np.allclose(d.winter_ppt.values, obs / lt * own)
    assert np.allclose(out.summer_tmax, runs.summer_tmax)
    outside = ~out.model_year.between(*cf.DROUGHT_YEARS)
    assert np.allclose(out.loc[outside, "winter_ppt"], runs.loc[outside, "winter_ppt"])
