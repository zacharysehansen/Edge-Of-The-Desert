import pytest

from engine import supply as S

PHYSICAL = ("demand", "cap_delivered", "cap_used", "cap_stored", "reclaimed_used", "groundwater")


def test_cap_first_then_reclaimed_then_groundwater():
    s = S.allocate(100.0, 60.0, 30.0)
    assert (s.cap_used, s.reclaimed_used, s.groundwater, s.cap_stored) == (60.0, 30.0, 10.0, 0.0)
    s = S.allocate(100.0, 150.0, 30.0)
    assert (s.cap_used, s.reclaimed_used, s.groundwater, s.cap_stored) == (100.0, 0.0, 0.0, 50.0)


def test_zero_demand_stores_all_cap():
    s = S.allocate(0.0, 80.0, 30.0)
    assert (s.cap_used, s.reclaimed_used, s.groundwater, s.cap_stored) == (0.0, 0.0, 0.0, 80.0)


def test_full_shortage_leaves_groundwater_after_reclaimed():
    s = S.allocate(100.0, 0.0, 30.0)
    assert (s.cap_used, s.reclaimed_used, s.groundwater) == (0.0, 30.0, 70.0)
    s = S.allocate(100.0, 0.0, 0.0)
    assert s.groundwater == 100.0


def test_negative_inputs_refused():
    with pytest.raises(ValueError):
        S.allocate(-1.0, 0.0, 0.0)


def test_ledger_earns_after_cut_and_never_goes_negative():
    led = S.Ledger(cut_to_aquifer=0.05)
    r = led.step(S.allocate(0.0, 100.0, 0.0))
    assert r["credits_earned"] == pytest.approx(95.0)
    r = led.step(S.allocate(200.0, 0.0, 0.0))
    assert r["credits_recovered"] == pytest.approx(95.0)
    assert r["groundwater_without_credits"] == pytest.approx(105.0)
    assert led.balance == 0.0


def test_ledger_never_changes_physical_terms():
    demand = {y: 150_000.0 + 1000 * (y % 7) for y in range(2026, 2101)}
    reclaimed = {y: 20_000.0 for y in demand}
    for future in S.FUTURES:
        for drought in (False, True):
            a = S.run(demand, reclaimed, future, drought, start_balance=0.0)
            b = S.run(demand, reclaimed, future, drought, start_balance=5e6)
            for ra, rb in zip(a, b):
                assert all(ra[k] == rb[k] for k in PHYSICAL)


def test_shortage_follows_flow_class_and_drought_years():
    d = S.load()
    y0, y1 = d["drought_years"]
    assert S.cap_delivery("wet", False, 2030) >= S.cap_delivery("middle", False, 2030) \
        >= S.cap_delivery("dry", False, 2030)
    for f in S.FUTURES:
        assert S.cap_delivery(f, True, y0) <= S.cap_delivery(f, False, y0)
        assert S.cap_delivery(f, True, y1 + 1) == S.cap_delivery(f, False, y1 + 1)
        assert 0.0 <= S.cap_delivery(f, True, y0) <= d["allocation_af"]


def test_unknown_future_refused():
    with pytest.raises(ValueError):
        S.cap_delivery("hot", False, 2030)
