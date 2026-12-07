import numpy as np
import pandas as pd

from pipeline import budget as B, validation as V


def _world(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for y in range(1940, 2025):
        for z in B.ZONES:
            rows.append((y, z, "pumping", 50000 + 3000 * rng.normal()))
            rows.append((y, z, "recharge_incidental", 48000 + 3000 * rng.normal()))
            rows.append((y, z, "recharge_mountain_front", 1000.0))
    inputs = pd.DataFrame(rows, columns=["year", "zone", "term", "af"])
    flows = pd.DataFrame([{"year": y, "from": a, "to": b, "af": 0.0}
                          for y in range(1940, 2011, 5) for a, b in B.LINKS])
    heads = pd.DataFrame([{"year": y, "zone": z, "head_ft": 0.0}
                          for y in range(1940, 2011, 5) for z in B.ZONES + [""]])
    sy = pd.DataFrame({"zone": B.ZONES, "p10": [0.08] * 3, "median": [0.1] * 3})
    s = B.setup_from_inputs(inputs[inputs.year <= 2010], {z: 100.0 for z in B.ZONES}, flows, heads,
                            sy, {z: (0.0, 1.0, 0.0) for z in B.ZONES})
    p = B.Params(np.array([0.1, 0.1, 0.1]), np.array([500, 500, 500, 0, 0, 0.0]), np.zeros(3))
    return s, p, inputs


def _levels_from(s, run, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    sim = B.observed_equivalent(s, run["dH"])
    return pd.DataFrame([{"year": y, "zone": z, "median_rise_ft": sim[t, i] + noise * rng.normal(),
                          "flagged": False}
                         for t, y in enumerate(run["years"]) for i, z in enumerate(B.ZONES)])


def test_perfect_budget_passes_persistence_and_direction():
    s, p, inputs = _world()
    run = V.simulate(s, p, inputs)
    lv = _levels_from(s, run)
    t1, ok1 = V.criterion_persistence(s, run, lv)
    t2, ok2 = V.criterion_direction(s, run, lv)
    assert ok1 and ok2 and np.allclose(t1.rmse_budget, 0)


def test_direction_fails_when_sign_flips():
    s, p, inputs = _world()
    run = V.simulate(s, p, inputs)
    lv = _levels_from(s, run)
    lv.loc[lv.year.between(2011, 2024) & (lv.zone == "urban"), "median_rise_ft"] = 1.0
    run2 = dict(run, dH=run["dH"].copy())
    run2["dH"][run["years"] >= 2011, B.ZONES.index("urban")] = -1.0
    _, ok = V.criterion_direction(s, run2, lv)
    assert not ok


def test_gravity_chi_square():
    s, p, inputs = _world()
    run = V.simulate(s, p, inputs)
    rows = []
    for a, b in ((2016, 2018), (2018, 2019), (2019, 2021)):
        for z in B.ZONES:
            v = V.storage_ft(s, run, a, b, z)
            rows.append({"network": "tucson", "start": a, "end": b, "zone": z, "n": 10,
                         "mean_ft": v + 0.1, "se_ft": 0.1, "low95_ft": v - 0.096, "high95_ft": v + 0.296})
    g = pd.DataFrame(rows)
    t, ok, stat, cut = V.criterion_gravity(s, run, g)
    assert np.isclose(stat, 9.0) and ok and abs(cut - 16.92) < 0.01 and t.inside_95.all()
    g["mean_ft"] += 0.2
    _, ok2, stat2, _ = V.criterion_gravity(s, run, g)
    assert not ok2 and np.isclose(stat2, 81.0)


def test_storage_ft_sums_years_after_first_survey():
    s, p, inputs = _world()
    run = V.simulate(s, p, inputs)
    i = B.ZONES.index("urban")
    m = (run["years"] >= 2017) & (run["years"] <= 2018)
    assert np.isclose(V.storage_ft(s, run, 2016, 2018, "urban"), run["dS"][m, i].sum() / s.area_acres[i])


def test_levers_all_correct_with_positive_coupling():
    s, p, inputs = _world()
    t, ok = V.criterion_levers(s, p, inputs)
    assert ok and len(t) == 12


def test_lever_scaling_only_touches_test_years():
    s, p, inputs = _world()
    years = np.arange(1940, 2025)
    a = V.net_matrix(inputs, years)
    b = V.net_matrix(inputs, years, {("urban", "pumping"): 1.1})
    diff = (b - a)[:, B.ZONES.index("urban")]
    assert np.allclose(diff[years < 2011], 0) and np.all(diff[years >= 2011] < 0)


def test_declustered_total_counts_each_block_once():
    from pipeline import diagnosis_report as D
    rows = [{"zone": "recharge", "year": 2011, "rise_ft": 10.0, "in_grid": True, "block": 1}] * 9
    rows += [{"zone": "recharge", "year": 2011, "rise_ft": 0.0, "in_grid": True, "block": b} for b in (2, 3)]
    rows += [{"zone": z, "year": 2011, "rise_ft": 1.0, "in_grid": True, "block": 1} for z in ("urban", "river")]
    t = D.totals(pd.DataFrame(rows), 2011, 2011).set_index("zone")
    assert t.loc["recharge", "median_all_wells"] == 10.0
    assert np.isclose(t.loc["recharge", "declustered_in_grid"], 10 / 3)
