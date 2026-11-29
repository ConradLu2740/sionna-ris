#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Phase optimization on top of the module (app-layer demo).

The module computes channels; optimization lives outside it. This demo
compares four phase policies for one (TX, RX) pair over one 16-element
panel:

- zero:      all phases 0
- random:    uniform phases (seeded)
- conjugate: per-element conjugate matching (the continuous optimum)
- conj-2bit: conjugate phases quantized to 2 bits (the engineering case)

Run: python examples/phase_optimization.py
"""

import numpy as np

from sionna_ris import PanelSpec, PhaseSchedule
from sionna_ris.backend import FreeSpaceBackend

WAVELENGTH = 0.01
RNG = np.random.default_rng(7)


def main():
    panel = PanelSpec(center=[1.0, 2.0, 1.5], normal=[0, 1, 0],
                      layout=(4, 4, 0.1))            # 16 elements
    tx = np.array([[-3.5, 4.0, 0.0]])                # 1 AP antenna
    rx = np.array([[2.0, 1.25, 0.0]])                # 1 target point
    n = panel.num_elements

    backend = FreeSpaceBackend()
    h_tx = backend.tx_to_elements(tx, panel, WAVELENGTH)    # [1, N]
    h_rx = backend.elements_to_rx(rx, panel, WAVELENGTH)    # [N, 1]
    channel = backend.per_element_channels(tx, rx, panel, WAVELENGTH)

    def gain(phases):
        H = channel.apply(PhaseSchedule(phases[None, :]))[0, 0, 0]
        return abs(H)

    base = gain(np.zeros(n))
    random = gain(RNG.uniform(-np.pi, np.pi, size=n))
    conj_phase = -np.angle(h_tx[0] * h_rx[:, 0])
    conj = gain(conj_phase)
    bits = 2
    levels = 2 ** bits
    quantized = np.round(conj_phase / (2 * np.pi) * levels) * (2 * np.pi) / levels
    q_conj = gain(quantized)

    # 指向别处的代价：对另一个目标点，共轭波束塌下来
    rx_other = np.array([[2.0, -0.25, 0.0]])
    h_rx_other = backend.elements_to_rx(rx_other, panel, WAVELENGTH)
    channel_other = backend.per_element_channels(tx, rx_other, panel, WAVELENGTH)
    conj_other = abs(channel_other.apply(
        PhaseSchedule(conj_phase[None, :]))[0, 0, 0])
    zero_other = abs(channel_other.apply(
        PhaseSchedule(np.zeros((1, n))))[0, 0, 0])

    print(f"elements: {n}, wavelength: {WAVELENGTH} m")
    print(f"zero-phase |H|      = {base:.6f}  (0.0 dB)")
    print(f"random    |H|       = {random:.6f}  "
          f"({20 * np.log10(random / base):+.2f} dB)")
    print(f"conjugate |H|       = {conj:.6f}  "
          f"({20 * np.log10(conj / base):+.2f} dB)")
    print(f"conj-2bit |H|       = {q_conj:.6f}  "
          f"({20 * np.log10(q_conj / base):+.2f} dB, "
          f"quantization cost {20 * np.log10(conj / q_conj):.2f} dB)")
    print(f"single-element ref  = {abs(h_tx[0, 0] * h_rx[0, 0]):.6f}")
    print(f"conjugate / single  = {conj / abs(h_tx[0, 0] * h_rx[0, 0]):.2f} "
          f"(N={n})")
    print(f"beam at other point: zero {zero_other:.6f} -> conj {conj_other:.6f} "
          f"({20 * np.log10(conj_other / zero_other):+.2f} dB)")


if __name__ == "__main__":
    main()
