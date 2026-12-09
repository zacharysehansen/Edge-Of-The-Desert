"""OSC output tests.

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

from engine.contract import OUTPUT_IDS, output_record
from engine.osc import OscEmitter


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


def _outputs(beyond: bool = False) -> dict:
    """One year of records for every output, as the budget engine will emit them."""
    return {
        key: {**output_record(key, 1.0, display_min=0.0, display_max=2.0,
                              beyond_evidence=beyond), "year": 2030}
        for key in OUTPUT_IDS
    }


class TestOscEmitter:

    def test_send_tick_emits_all_outputs(self, osc_capture):
        cap, port = osc_capture
        cap.clear()
        sent = OscEmitter(host="127.0.0.1", port=port, prefix="/eotd").send_tick(_outputs())
        time.sleep(0.1)
        assert sent == len(OUTPUT_IDS)
        addresses = {addr for addr, _ in cap.messages}
        for key in OUTPUT_IDS:
            assert f"/eotd/{key}" in addresses, f"Missing OSC message for {key}"

    def test_message_schema(self, osc_capture):
        """Each message carries 7 floats: value, display_min/max, band_low/high, beyond_evidence, year."""
        cap, port = osc_capture
        cap.clear()
        OscEmitter(host="127.0.0.1", port=port, prefix="/test").send_tick(_outputs())
        time.sleep(0.1)
        msgs = [(a, args) for a, args in cap.messages if a.startswith("/test/")]
        assert msgs
        for addr, args in msgs:
            assert len(args) == 7, f"{addr}: expected 7 args, got {len(args)}"
            assert all(isinstance(a, float) for a in args), addr

    def test_beyond_evidence_flag(self, osc_capture):
        """beyond_evidence=True sends 1.0, False sends 0.0."""
        cap, port = osc_capture
        cap.clear()
        emitter = OscEmitter(host="127.0.0.1", port=port, prefix="/ev")
        emitter.send_tick(_outputs(beyond=True))
        emitter.send_tick(_outputs(beyond=False))
        time.sleep(0.1)
        flags = [args[5] for a, args in cap.messages if a == "/ev/river"]
        assert flags == [1.0, 0.0]

    def test_configurable_prefix(self, osc_capture):
        cap, port = osc_capture
        cap.clear()
        OscEmitter(host="127.0.0.1", port=port, prefix="/custom/prefix").send_tick(_outputs())
        time.sleep(0.1)
        assert any(a.startswith("/custom/prefix/") for a, _ in cap.messages)


def test_full_run_ticks_go_out_over_osc():
    from engine import groundwater as G

    port = 9417
    cap = OscCapture(port)
    cap.start()
    try:
        emitter = OscEmitter(port=port)
        for tick in G.ticks(G.run(["W-3"], "middle", False))[:3]:
            emitter.send_tick(tick)
        deadline = time.time() + 2
        while len(cap.messages) < 6 and time.time() < deadline:
            time.sleep(0.02)
    finally:
        cap.stop()
    addresses = {a for a, _ in cap.messages}
    assert {"/eotd/urban_groundwater", "/eotd/recharge_groundwater"} <= addresses
    assert any(args[-1] == 2026.0 for _, args in cap.messages)
