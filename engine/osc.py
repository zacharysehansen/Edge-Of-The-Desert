"""OSC output for sonification — PHASE4.md ticket 20.

Emits every engine output over Open Sound Control at each tick.
The sonification team (TouchDesigner, Max/MSP) maps values to sound
using the declared display range as the full-swing reference.

    from engine.osc import OscEmitter

    osc = OscEmitter(host="127.0.0.1", port=9000, prefix="/eotd")
    osc.send_tick(outputs)  # sends one message per output

OSC address pattern: ``{prefix}/{output_name}``
  e.g. ``/eotd/groundwater``, ``/eotd/grace``

Each message carries floats in order:
  value, display_min, display_max, band_low, band_high,
  beyond_evidence (0.0 or 1.0), year
"""

from __future__ import annotations

from pythonosc import udp_client

from engine.models import MODEL_IDS

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 9000
DEFAULT_PREFIX = "/eotd"


class OscEmitter:
    """Sends engine outputs over OSC/UDP."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        prefix: str = DEFAULT_PREFIX,
    ):
        self.host = host
        self.port = port
        self.prefix = prefix.rstrip("/")
        self._client = udp_client.SimpleUDPClient(host, port)

    def send_tick(self, outputs: dict) -> int:
        """Send one OSC message per output.  Returns the number of messages sent."""
        sent = 0
        for key in MODEL_IDS:
            rec = outputs.get(key)
            if rec is None:
                continue
            address = f"{self.prefix}/{key}"
            self._client.send_message(address, [
                float(rec["value"]),
                float(rec["display_min"]),
                float(rec["display_max"]),
                float(rec["band_low"]),
                float(rec["band_high"]),
                1.0 if rec.get("beyond_evidence") else 0.0,
                float(rec.get("year", 0)),
            ])
            sent += 1
        return sent

    def send_wui(self, wui: dict) -> None:
        """Send WUI exposure as a single OSC message."""
        self._client.send_message(f"{self.prefix}/wui", [
            float(wui.get("wui_acres", 0)),
            float(wui.get("structures_exposed", 0)),
            float(wui.get("total_developed_acres", 0)),
        ])
