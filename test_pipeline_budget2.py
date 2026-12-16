import numpy as np

from pipeline import budget2 as b2


def test_merge_sums_urban_and_river():
    net3 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # recharge, urban, river
    assert np.allclose(b2.merge(net3), [[1.0, 5.0], [4.0, 11.0]])


def test_run_conserves_water():
    area = np.array([1000.0, 2000.0])
    p = [0.1, 0.2, 5.0, 3.0, 4.0, 10.0, -20.0]
    net = np.array([[100.0, -50.0]] * 5)
    r = b2.run(area, p, net, np.arange(5))
    # storage change equals level change times specific yield times area
    assert np.allclose(r["dS"], r["dH"] * np.array([0.1, 0.2]) * area)
    # the link between the zones moves water without making or losing it
    zero = [0.1, 0.2, 5.0, 0.0, 0.0, 0.0, 0.0]
    r0 = b2.run(area, zero, net, np.arange(5))
    assert np.allclose(r0["dS"].sum(axis=1), net.sum(axis=1))
