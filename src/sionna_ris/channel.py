# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""RIS channel composition and channel impulse response."""

from typing import Optional, Tuple

import numpy as np

from sionna_ris.phase import PhaseSchedule

C = 299_792_458.0  # speed of light [m/s]


class RISChannel:
    """Per-element two-hop channel with phase-schedule composition.

    Holds the building blocks of a RIS channel: ``h_tx`` (each endpoint to
    each element) and ``h_rx`` (each element to each endpoint), both in the
    kernel's passband convention ``e^{+jkd}``.

    CIR convention (pinned by the spec): the frequency response of the
    two-hop path through element ``n`` is
    ``H(f) = a_n * exp(+j*2*pi*f*tau_n)`` with
    ``tau_n = (d_tx + d_rx) / c >= 0``, i.e., the CIR time zero is the TX
    emission instant and all taps sit at positive delays. The inverse
    transform that reconstructs ``H`` from the taps uses the ``e^{+j2pi ft}``
    sign, matching the passband convention.

    :meth:`cir` returns the phase-agnostic taps of the passive panel (all
    element phases zero); composing them with a phase schedule is
    documented on :meth:`cir`.

    Args:
        h_tx: TX endpoints to elements, shape ``[A, N]``.
        h_rx: Elements to RX endpoints, shape ``[N, B]``.
        wavelength: Carrier wavelength in meters.
        tx_points: Optional TX endpoint coordinates, shape ``[A, 3]``.
            Required by :meth:`cir`.
        element_points: Optional element coordinates, shape ``[N, 3]``.
            Required by :meth:`cir`.
        rx_points: Optional RX endpoint coordinates, shape ``[B, 3]``.
            Required by :meth:`cir`.
    """

    def __init__(self,
                 h_tx: np.ndarray,
                 h_rx: np.ndarray,
                 wavelength: float,
                 tx_points: Optional[np.ndarray] = None,
                 element_points: Optional[np.ndarray] = None,
                 rx_points: Optional[np.ndarray] = None):
        h_tx = np.asarray(h_tx, dtype=np.complex128)
        h_rx = np.asarray(h_rx, dtype=np.complex128)
        if h_tx.ndim != 2 or h_rx.ndim != 2:
            raise ValueError("h_tx and h_rx must be 2-D")
        if h_tx.shape[1] != h_rx.shape[0]:
            raise ValueError(
                f"element dimension mismatch: "
                f"h_tx {h_tx.shape} vs h_rx {h_rx.shape}")
        if wavelength <= 0:
            raise ValueError(f"wavelength must be positive, got {wavelength}")
        self.h_tx = h_tx
        self.h_rx = h_rx
        self.wavelength = float(wavelength)
        self.tx_points = self._opt_points(tx_points, h_tx.shape[0], "tx_points")
        self.element_points = self._opt_points(element_points, h_tx.shape[1],
                                              "element_points")
        self.rx_points = self._opt_points(rx_points, h_rx.shape[1], "rx_points")

    @staticmethod
    def _opt_points(points, expected, name):
        if points is None:
            return None
        points = np.asarray(points, dtype=np.float64)
        if points.shape != (expected, 3):
            raise ValueError(
                f"{name} must have shape [{expected},3], got {points.shape}")
        return points

    def apply(self, schedule: PhaseSchedule) -> np.ndarray:
        """Compose the end-to-end channel for every configuration.

        Args:
            schedule: Phase schedule with ``N`` matching the element count.

        Returns:
            Composed channel ``H(t)``, shape ``[T, B, A]``, entry
            ``H[t, b, a] = sum_n h_rx[n, b] * Phi[t, n] * h_tx[a, n]``.

        Raises:
            ValueError: If the schedule's element count differs.
        """
        if schedule.num_elements != self.h_tx.shape[1]:
            raise ValueError(
                f"schedule has {schedule.num_elements} elements, "
                f"panel has {self.h_tx.shape[1]}")
        phi = schedule.as_complex()
        return np.einsum("nb,tn,an->tba", self.h_rx, phi, self.h_tx)

    def cir(self) -> Tuple[np.ndarray, np.ndarray]:
        """Channel impulse response taps of the two-hop paths.

        The taps are phase-agnostic: they contain no phase-schedule
        contribution and describe the passive panel with all element
        phases zero.

        Returns:
            ``(delays, amps)`` each of shape ``[A, B, N]``: tap delay
            ``tau[a, b, n] = (d(tx_a, el_n) + d(el_n, rx_b)) / c >= 0`` and
            tap amplitude ``h_tx[a, n] * h_rx[n, b]``. To impose a phase
            schedule, the user scales tap ``n`` of configuration ``t`` by
            ``Phi[t, n]`` from ``PhaseSchedule.as_complex()`` (shape
            ``[T, N]``) and sums over ``n``; the result equals
            :meth:`apply` for that configuration.

        Raises:
            ValueError: If the channel was built without point sets.
        """
        if (self.tx_points is None or self.element_points is None
                or self.rx_points is None):
            raise ValueError(
                "cir() requires tx_points, element_points and rx_points; "
                "construct RISChannel with them")
        d_tx = np.linalg.norm(self.tx_points[:, None, :]
                              - self.element_points[None, :, :],
                              axis=-1)                            # [A,N]
        d_rx = np.linalg.norm(self.element_points[:, None, :]
                              - self.rx_points[None, :, :],
                              axis=-1)                            # [N,B]
        delays = (d_tx[:, None, :]
                  + d_rx.T[None, :, :]) / C                      # [A,B,N]
        amps = (self.h_tx[:, None, :]
                * self.h_rx.T[None, :, :])                       # [A,B,N]
        return delays, amps
