"""Edge of the Desert — simulation engine.

The single source of truth for inference.  Wraps the six ONNX models (Layer 1),
the structural arithmetic (Layer 2), and mean-reversion integration (Layer 3)
into a stateless ``simulate()`` that returns the §8 output contract.

    from engine import simulate

    trajectory = simulate(
        deltas={"irrigation_total_withdrawal_mgd": -60},
        month=7,
        duration_months=12,
    )
    for name, output in trajectory.items():
        print(name, output["value"], output["unit"])
"""

from engine.simulate import simulate
from engine.stock_flow import StockFlowEngine
from engine.equilibrium import EquilibriumEmulator
from engine.climate import ClimateFuture
from engine.tokens import TokenGeometry, TokenSet, TOKEN_DEFS
from engine.session import Session

__all__ = [
    "simulate",
    "StockFlowEngine",
    "EquilibriumEmulator",
    "ClimateFuture",
    "TokenGeometry",
    "TokenSet",
    "TOKEN_DEFS",
    "Session",
]
