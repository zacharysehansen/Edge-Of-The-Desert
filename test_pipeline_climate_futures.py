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


def test_runs_file_is_already_bias_corrected():
    """greenness_report and demand_report take each run's 2013 to 2032 base from
    climate_futures_runs.csv as it is, which is right only if that file holds the
    corrected runs (a second correction ran until 2026-12-16)."""
    from pipeline.paths import GENERATED
    runs = pd.read_csv(GENERATED / "climate_futures_runs.csv")
    fut = pd.read_csv(GENERATED / "climate_futures.csv")
    fut = fut[fut.drought == "off"].drop_duplicates(["run", "zone", "model_year"])
    m = fut.merge(runs, on=["run", "zone", "model_year"], suffixes=("_f", "_r"))
    assert len(m) > 1000
    for c in ("winter_ppt", "summer_ppt", "summer_tmean"):
        assert np.allclose(m[f"{c}_f"], m[f"{c}_r"], rtol=1e-3, atol=1e-3), c
