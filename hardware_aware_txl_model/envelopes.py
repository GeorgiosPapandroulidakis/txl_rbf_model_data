"""
envelopes.py -- programmable range of the RRAM elements of the fabricated TXL macro.

The envelope fixes which element resistances can be programmed and therefore where the window edges of a cell can
be placed (through the edge laws of cell.py):
  formed state U(10, 30) kOhm; fresh targets 30 kOhm - 600 kOhm (upward from the formed state; about 600 kOhm is
  the upward limit of 50 us write-and-verify at 5 V); resistance-lowering updates only down to 50 kOhm (access-device
  floor at a 6 V gate); 50 us pulses.
Requested windows outside this range are clipped to the nearest realisable window (memory.TXLArray.clip_edges).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field


@dataclass(frozen=True)
class Envelope:
    name: str
    r_min: float                      # lowest fresh target (ohm)
    r_max: float                      # highest target (ohm)
    r_form_range: tuple               # formed state ~ U(lo, hi) (ohm)
    r_floor_down: float               # lowest state reachable by a DOWNWARD update (ohm); 0 = no floor
    v_pren: float = 6.0
    width_us: float = 50.0            # pulse plateau for normal targets
    width_wide_us: float = 50.0       # plateau for targets above r_wide
    r_wide: float = float("inf")
    simulate_writes: bool = True      # False: idealised programming (lognormal error sigma_prog, mean cost)
    sigma_prog: float = 0.017         # idealised programming only: lognormal programmed-state error
    status: str = ""                  # "hardware basis" / "projected" / "concept bound"

    def to_dict(self):
        return asdict(self)


E1 = Envelope("E1", r_min=30e3, r_max=600e3, r_form_range=(10e3, 30e3), r_floor_down=50e3, v_pren=6.0,
              status="fabricated macro")
ENVELOPES = {"E1": E1, "fabricated": E1}


def get(env) -> Envelope:
    return ENVELOPES[env] if isinstance(env, str) else env
