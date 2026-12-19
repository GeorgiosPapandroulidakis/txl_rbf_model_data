"""
energy.py -- energy and latency bookkeeping of the TXL model.

Search: E_cell_search per occupied cell and search (default 0.45 pJ: 32-cell row tile with its sense amplifier and
shared control, Spectre simulation of the 180 nm macro at 25 ns evaluation / 37 ns cycle). Memory is allocated
dynamically, so a search of M rows with D features costs M x D x E_cell_search; no fixed 32 x 48 tile is assumed.
Readout and the digital controller are not included in the search figure (set `readout_pJ_per_row` and
`node_scale` if needed). Writes: device energy from the RRAM model (write_verify) plus an optional programming
driver term per pulse.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Horowitz, ISSCC 2014 (45 nm), pJ per operation, for the digital controller (optional bookkeeping)
DIGITAL_PJ = {"add8": 0.03, "add16": 0.05, "add32": 0.1, "mul8": 0.2, "mul16": 0.6, "mul32": 3.1,
              "fadd16": 0.4, "fmul16": 1.1, "fadd32": 0.9, "fmul32": 3.7, "cmp8": 0.03, "cmp16": 0.05,
              "sram_byte": 10.0 / 8, "exp32": 20.0}


@dataclass
class EnergyModel:
    timing: str = "T2"                 # kept for API compatibility (cell card / matchline card name)
    e_cell_search_pJ: float = 0.45     # per occupied cell and search
    search_cycle_ns: float = 37.0
    readout_pJ_per_row: float = 0.0    # optional multi-bit readout per row and search
    adc_bits: int = 6
    node_scale: float = 1.0
    write_driver: bool = False         # add the programming driver power during each pulse
    p_prog_W: float = 22e-3
    e_verify_J: float = 8.2e-9
    pulse_s: float = 52e-6

    def search_J(self, rows, cols):
        return rows * cols * self.e_cell_search_pJ * 1e-12

    def readout_J(self, rows, cols, bits=None):
        return rows * self.readout_pJ_per_row * 1e-12

    def search_s(self, cols, bits=None):
        return self.search_cycle_ns * 1e-9

    def digital_J(self, **ops):
        return self.node_scale * sum(DIGITAL_PJ[k] * v for k, v in ops.items()) * 1e-12

    def write_J(self, device_J, pulses, pulse_s=None):
        e = device_J
        if self.write_driver:
            e = e + pulses * (self.p_prog_W * (self.pulse_s if pulse_s is None else pulse_s) + self.e_verify_J)
        return e

    def summary(self):
        return dict(e_cell_search_pJ=self.e_cell_search_pJ, search_cycle_ns=self.search_cycle_ns,
                    write_driver=self.write_driver)
