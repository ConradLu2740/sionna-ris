# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Backend protocol for per-element RIS channels."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from sionna_ris.channel import RISChannel
from sionna_ris.occlusion import mask_from_spheres
from sionna_ris.panel import PanelSpec


@runtime_checkable
class Backend(Protocol):
    """Produces per-element RIS channels from geometry.

    Two implementations exist: :class:`FreeSpaceBackend` (pure numpy) and
    the sionna-rt backend (ray-traced occlusion). Both share the three
    methods below; ``per_element_channels`` is the convenience combo of
    the two building-block methods.
    """

    def tx_to_elements(self,
                       tx_points: np.ndarray,
                       panel: PanelSpec,
                       wavelength: float,
                       amplitude: float = 1.0,
                       exponent: float = 1.0,
                       occluders=None) -> np.ndarray:
        """TX endpoints to elements, shape ``[A, N]``."""
        ...

    def elements_to_rx(self,
                       rx_points: np.ndarray,
                       panel: PanelSpec,
                       wavelength: float,
                       amplitude: float = 1.0,
                       exponent: float = 1.0,
                       occluders=None) -> np.ndarray:
        """Elements to RX endpoints, shape ``[N, B]``."""
        ...

    def per_element_channels(self,
                             tx_points: np.ndarray,
                             rx_points: np.ndarray,
                             panel: PanelSpec,
                             wavelength: float,
                             amplitude: float = 1.0,
                             exponent: float = 1.0,
                             occluders=None) -> RISChannel:
        """Both building blocks as one :class:`RISChannel`."""
        ...


def _occluder_masks(from_pts, to_pts, elements, occluders,
                    sphere_mask_fn=mask_from_spheres):
    """Resolve ``occluders`` to ``(mask_from, mask_to)`` or ``(None, None)``.

    ``occluders`` is either a sequence of :class:`Sphere` (masked through
    ``sphere_mask_fn`` per leg, so a backend can swap the numpy criterion
    for ray tracing) or an :class:`ExternalMaskProvider` (precomputed
    per-leg masks). Either endpoint may be ``None`` when only one leg is
    needed; that leg's mask is then ``None``.
    """
    if occluders is None:
        return None, None
    if isinstance(occluders, Sequence) \
            and not isinstance(occluders, (str, bytes)):
        spheres = list(occluders)
        mask_from = (sphere_mask_fn(from_pts, elements, spheres)
                     if from_pts is not None else None)
        mask_to = (sphere_mask_fn(to_pts, elements, spheres).T
                   if to_pts is not None else None)
        return mask_from, mask_to
    # ExternalMaskProvider (or anything exposing tx_mask / rx_mask)
    return occluders.tx_mask, occluders.rx_mask
