import numpy as np
import pandas as pd

from pipeline import adwr_model as am, budget as B, budget_inputs as bi


def _setup(n_years=71, seed=0):
    rng = np.random.default_rng(seed)
    years = np.arange(1940, 1940 + n_years)
    terms = []
    for y in years:
        for z in B.ZONES:
            terms.append((y, z, "pumping", 50000 + 1000 * rng.normal()))
            terms.append((y, z, "recharge_incidental", 40000 + 5000 * rng.normal()))
    inputs = pd.DataFrame(terms, columns=["year", "zone", "term", "af"])
    flows, heads = [], []
    for y in range(1940, 2011, 5):
        for a, b in B.LINKS:
            flows.append({"year": y, "from": a, "to": b, "af": 1000.0})
        for z in B.ZONES + [""]:
            heads.append({"year": y, "zone": z, "head_ft": 2000.0 - (y - 1940) * 0.5})
    sy = pd.DataFrame({"zone": B.ZONES, "p10": [0.08, 0.09, 0.12], "median": [0.12, 0.12, 0.16]})
    w = {z: (0.4, 0.55, 0.05) for z in B.ZONES}
    area = {z: 300.0 for z in B.ZONES}
    return B.setup_from_inputs(inputs, area, pd.DataFrame(flows), pd.DataFrame(heads), sy, w)


def _levels(s, p, test_value=0.0):
    sim = B.observed_equivalent(s, B.run(s, p)["dH"])
    rows = [{"year": y, "zone": z, "median_rise_ft": sim[t, i], "flagged": False}
            for t, y in enumerate(s.years) for i, z in enumerate(B.ZONES)]
    lv = pd.DataFrame(rows)
    extra = [{"year": y, "zone": z, "median_rise_ft": test_value, "flagged": False}
             for y in range(2011, 2025) for z in B.ZONES]
    return pd.concat([lv, pd.DataFrame(extra)], ignore_index=True)


def test_mass_balance_every_year():
    s = _setup()
    p = B.Params(np.array([0.1, 0.12, 0.15]), np.array([10, 200, 3000, 0, 50, 400.0]),
                 np.array([1000, -2000, 500.0]))
    terms, ds = B.budget_table(s, p)
    total = terms.groupby(["year", "zone"]).af.sum().reset_index().merge(ds, on=["year", "zone"])
    assert np.allclose(total.af, total.dS_af, atol=1e-6)
    store = ds.zone.map(dict(zip(B.ZONES, p.sy * s.area_acres)))
    assert np.allclose(ds.dS_af / store, ds.dH_ft)


def test_interzone_flows_cancel():
    s = _setup()
    p = B.Params(np.array([0.1, 0.12, 0.15]), np.array([10, 200, 3000, 0, 0, 0.0]), np.zeros(3))
    terms, _ = B.budget_table(s, p)
    inner = terms[terms.term.str.startswith("flow_") & ~terms.term.str.endswith("rest")]
    assert np.allclose(inner.groupby("year").af.sum(), 0.0)


def test_calibration_never_reads_test_years():
    s = _setup()
    truth = B.Params(np.array([0.1, 0.11, 0.14]), np.array([0, 0, 2000, 0, 0, 0.0]),
                     np.array([2000, -3000, 1000.0]))
    sy0 = np.array([0.12, 0.12, 0.16])
    p1, _ = B.calibrate(s, _levels(s, truth, test_value=0.0), sy0)
    p2, _ = B.calibrate(s, _levels(s, truth, test_value=1e6), sy0)
    assert np.allclose(p1.vector(), p2.vector())


def test_specific_yield_stays_in_bounds():
    s = _setup()
    truth = B.Params(np.array([0.3, 0.3, 0.3]), np.zeros(6), np.zeros(3))
    p, _ = B.calibrate(s, _levels(s, truth), np.array([0.12, 0.12, 0.16]))
    assert np.all(p.sy >= s.sy_bounds[:, 0] - 1e-12)
    assert np.all(p.sy <= B.SY_MAX + 1e-12)


def test_measurement_weights():
    jan = B.measurement_weights(pd.Series([1] * 10))
    assert np.isclose(sum(jan), 1.0)
    assert np.isclose(jan[0], 1 - 2.5 / 12) and np.isclose(jan[2], 0.0)
    dec = B.measurement_weights(pd.Series([12] * 10))
    assert np.isclose(dec[0], 0.0) and np.isclose(dec[2], 1.5 / 12)


def test_read_formatted_heads(tmp_path):
    f = tmp_path / "h.hds"
    lines = []
    for kper in (1, 6):
        for lay in (1, 2, 3):
            lines.append(f"     1{kper:5d}   3.660000E+02   3.660000E+02             HEAD   "
                         f"100   130{lay:6d} (20f7.1)")
            vals = [kper * 10.0 + lay] * (am.NROW * am.NCOL)
            for i in range(0, len(vals), 20):
                lines.append("".join(f"{v:7.1f}" for v in vals[i:i + 20]))
    f.write_text("\n".join(lines) + "\n")
    h = am.read_formatted_heads(f)
    assert sorted(h) == [1940, 1945]
    assert h[1945].shape == (3, am.NROW, am.NCOL) and h[1945][2, 0, 0] == 63.0


def test_fit_choose_prefers_true_form():
    rng = np.random.default_rng(1)
    w, s = rng.uniform(50, 300, 60), rng.uniform(100, 350, 60)
    y = 5000 + 80 * np.clip(w - 150, 0, None) + rng.normal(0, 100, 60)
    fit = bi.fit_choose(bi.natural_forms(w, s), (w, s), y)
    assert fit["form"].startswith("threshold")


def test_fixed_k_calibration_keeps_k_and_ignores_test_years():
    s = _setup()
    k = np.array([10, 200, 3000, 0, 50, 400.0])
    truth = B.Params(np.array([0.1, 0.11, 0.14]), k, np.array([2000, -3000, 1000.0]))
    sy0 = np.array([0.12, 0.12, 0.16])
    p1, info = B.calibrate(s, _levels(s, truth, 0.0), sy0, k_fixed=k)
    p2, _ = B.calibrate(s, _levels(s, truth, 1e6), sy0, k_fixed=k)
    assert np.allclose(p1.k, k) and np.allclose(p1.vector(), p2.vector())
    assert np.allclose(p1.sy, truth.sy, atol=1e-4)
