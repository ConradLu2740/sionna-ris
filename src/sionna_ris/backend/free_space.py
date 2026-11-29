# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Free-space backend: pure-geometry per-element channels."""

import numpy as np

from sionna_ris.backend.base import _occluder_masks, apply_element_factor
from sionna_ris.channel import RISChannel
from sionna_ris.geometry import free_space_channel


class FreeSpaceBackend:
    """Per-element RIS channels from free-space geometry.

    Occlusion comes either from spherical occluders (point-to-segment
    criterion, matching the analytic reference) or from precomputed masks
    supplied through an :class:`ExternalMaskProvider`. No sionna
    dependency.
    """

    def tx_to_elements(self,
                       tx_points: np.ndarray,
                       panel,
                       wavelength: float,
                       amplitude: float = 1.0,
                       exponent: float = 1.0,
                       occluders=None) -> np.ndarray:
        """TX endpoints to elements, shape ``[A, N]``, occlusion applied."""
        tx_points = np.asarray(tx_points, dtype=np.float64)
        h = free_space_channel(tx_points, panel.element_positions, wavelength,
                               amplitude=amplitude, exponent=exponent)
        h = apply_element_factor(h, tx_points, panel.element_positions, panel)
        mask_from, _ = _occluder_masks(tx_points, None,
                                       panel.element_positions, occluders)
        if mask_from is not None:
            h = h * mask_from
        return h

    def elements_to_rx(self,
                       rx_points: np.ndarray,
                       panel,
                       wavelength: float,
                       amplitude: float = 1.0,
                       exponent: float = 1.0,
                       occluders=None) -> np.ndarray:
        """Elements to RX endpoints, shape ``[N, B]``, occlusion applied."""
        rx_points = np.asarray(rx_points, dtype=np.float64)
        h = free_space_channel(panel.element_positions, rx_points, wavelength,
                               amplitude=amplitude, exponent=exponent)
        # from/to 按信号传播方向传（阵元 -> rx），因子才是 [N, B]；
        # 传反了会算出 [B, N] 的因子，N=B 时转置错值、N!=B 时广播失败。
        h = apply_element_factor(h, panel.element_positions, rx_points, panel)
        _, mask_to = _occluder_masks(None, rx_points,
                                     panel.element_positions, occluders)
        if mask_to is not None:
            h = h * mask_to
        return h

    def per_element_channels(self,
                              tx_points: np.ndarray,
                              rx_points: np.ndarray,
                              panel,
                              wavelength: float,
                              amplitude: float = 1.0,
                              exponent: float = 1.0,
                              occluders=None) -> RISChannel:
        """Both legs as one :class:`RISChannel`, occlusion applied."""
        tx_points = np.asarray(tx_points, dtype=np.float64)
        rx_points = np.asarray(rx_points, dtype=np.float64)
        h_tx = self.tx_to_elements(tx_points, panel, wavelength,
                                   amplitude=amplitude, exponent=exponent,
                                   occluders=occluders)
        h_rx = self.elements_to_rx(rx_points, panel, wavelength,
                                   amplitude=amplitude, exponent=exponent,
                                   occluders=occluders)
        return RISChannel(h_tx, h_rx, wavelength,
                          tx_points=tx_points,
                          element_points=panel.element_positions,
                          rx_points=rx_points)
