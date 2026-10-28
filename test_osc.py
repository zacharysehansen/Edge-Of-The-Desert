"""OSC output test — PHASE4.md ticket 20.

Verifies that the OSC emitter sends correctly structured messages
for every output at each tick.

    pytest test_osc.py -v
"""

from __future__ import annotations

import socket
import threading
import time

import pytest
from pythonosc import dispatcher, osc_server

from engine.models import MODEL_IDS
from engine.osc import OscEmitter
from engine.session import Session
from engine.tokens import TokenGeometry


class OscCapture:
    """Captures OSC messages on a local UDP port."""

    def __init__(self, port: int):
        self.port = port
        self.messages: list[tuple[str, list]] = []
        self._disp = dispatcher.Dispatcher()
        self._disp.set_default_handler(self._handler)
        self._server = osc_server.ThreadingOSCUDPServer(
            ("127.0.0.1", port), self._disp,
        )
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _handler(self, address: str, *args) -> None:
        self.messages.append((address, list(args)))

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()

    def clear(self) -> None:
        self.messages.clear()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def osc_capture():
    port = _free_port()
    cap = OscCapture(port)
    cap.start()
    yield cap, port
    cap.stop()


class TestOscEmitter:

    def test_send_tick_emits_all_outputs(self, osc_capture):
        cap, port = osc_capture
        cap.clear()

        emitter = OscEmitter(host="127.0.0.1", port=port, prefix="/eotd")

        from engine.stock_flow import StockFlowEngine
        eng = StockFlowEngine(tier="local")
        state = eng.initial_stocks()
        _, outputs = eng.step(state, {})

        sent = emitter.send_tick(outputs)
        time.sleep(0.1)

        assert sent == len(MODEL_IDS)
        addresses = {addr for addr, _ in cap.messages}
        for key in MODEL_IDS:
            assert f"/eotd/{key}" in addresses, f"Missing OSC message for {key}"

    def test_message_schema(self, osc_capture):
        """Each message carries 7 floats: value, display_min/max, band_low/high, beyond_evidence, year."""
        cap, port = osc_capture
        cap.clear()

        emitter = OscEmitter(host="127.0.0.1", port=port, prefix="/test")

        from engine.stock_flow import StockFlowEngine
        eng = StockFlowEngine(tier="local")
        state = eng.initial_stocks()
        _, outputs = eng.step(state, {})
        emitter.send_tick(outputs)
        time.sleep(0.1)

        for addr, args in cap.messages:
            if not addr.startswith("/test/"):
                continue
            assert len(args) == 7, f"{addr}: expected 7 args, got {len(args)}"
            for i, a in enumerate(args):
                assert isinstance(a, float), f"{addr} arg[{i}] is {type(a)}, expected float"

    def test_beyond_evidence_flag(self, osc_capture):
        """beyond_evidence=True sends 1.0, False sends 0.0."""
        cap, port = osc_capture
        cap.clear()

        emitter = OscEmitter(host="127.0.0.1", port=port, prefix="/ev")

        from engine.stock_flow import StockFlowEngine
        eng = StockFlowEngine(tier="local")
        # Run 200 years to get past NDVI's 24yr × 3 = 72yr threshold
        traj = eng.simulate(controls={}, horizon_years=200)
        emitter.send_tick(traj[-1])
        time.sleep(0.1)

        ndvi_msgs = [(a, args) for a, args in cap.messages if a == "/ev/ndvi"]
        assert ndvi_msgs, "No NDVI message received"
        beyond_flag = ndvi_msgs[0][1][5]
        assert beyond_flag == 1.0, f"NDVI at year 225 should be beyond_evidence (got {beyond_flag})"

    def test_configurable_prefix(self, osc_capture):
        cap, port = osc_capture
        cap.clear()

        emitter = OscEmitter(host="127.0.0.1", port=port, prefix="/custom/prefix")

        from engine.stock_flow import StockFlowEngine
        eng = StockFlowEngine(tier="local")
        state = eng.initial_stocks()
        _, outputs = eng.step(state, {})
        emitter.send_tick(outputs)
        time.sleep(0.1)

        addresses = {addr for addr, _ in cap.messages}
        assert any(a.startswith("/custom/prefix/") for a in addresses)


class TestSessionOsc:

    def test_session_emits_osc_on_tick(self, osc_capture):
        cap, port = osc_capture
        cap.clear()

        geo = TokenGeometry(domain_acres=2_254_643, irrigation_baseline_mgd=2744.47)
        session = Session(
            osc_host="127.0.0.1", osc_port=port, osc_prefix="/session",
            geometry=geo,
        )
        session.tick()
        time.sleep(0.1)

        addresses = {addr for addr, _ in cap.messages}
        for key in MODEL_IDS:
            assert f"/session/{key}" in addresses
        assert "/session/wui" in addresses
