# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""RIS panel specification: element layout or explicit element positions."""

from typing import Callable, Optional, Tuple

import numpy as np

ElementFactor = Optional[Callable[[np.ndarray, np.ndarray], float]]


class PanelSpec:
    """Geometry of one RIS panel.

    A panel is either described by a rectangular layout (``nx`` by ``ny``
    elements with a given ``spacing``, centered on the panel center and
    expanded along two in-plane axes derived from the normal), or by an
    explicit array of element positions. Exactly one of the two must be
    given.

    Args:
        center: Panel center, shape ``[3]``.
        normal: Panel plane normal, unit vector, shape ``[3]``.
        layout: Optional ``(nx, ny, spacing)`` tuple.
        positions: Optional explicit element positions, shape ``[N, 3]``.
        element_factor: Optional callable ``(k_in, k_out) -> float`` giving
            the per-element reradiation factor. ``None`` means isotropic.
    """

    def __init__(self,
                 center: np.ndarray,
                 normal: np.ndarray,
                 layout: Optional[Tuple[int, int, float]] = None,
                 positions: Optional[np.ndarray] = None,
                 element_factor: ElementFactor = None):
        center = np.asarray(center, dtype=np.float64)
        normal = np.asarray(normal, dtype=np.float64)
        if center.shape != (3,):
            raise ValueError(f"center must have shape (3,), got {center.shape}")
        if normal.shape != (3,):
            raise ValueError(f"normal must have shape (3,), got {normal.shape}")
        norm = np.linalg.norm(normal)
        if not np.isclose(norm, 1.0):
            raise ValueError(f"normal must be a unit vector, got norm {norm}")
        # Accept near-unit normals but use the exact unit vector, so the
        # in-plane axes stay orthogonal and unit-length.
        normal = normal / norm
        if (layout is None) == (positions is None):
            raise ValueError("exactly one of layout or positions must be given")
        if element_factor is not None and not callable(element_factor):
            raise ValueError("element_factor must be callable or None")

        self.center = center
        self.normal = normal
        self.element_factor = element_factor

        if positions is not None:
            positions = np.asarray(positions, dtype=np.float64)
            if (positions.ndim != 2 or positions.shape[1] != 3
                    or positions.shape[0] < 1):
                raise ValueError(
                    f"positions must have shape [N,3] with N>=1, "
                    f"got {positions.shape}")
            self._element_positions = positions
            self.layout = None
        else:
            nx, ny, spacing = layout
            if int(nx) != nx or int(ny) != ny or nx < 1 or ny < 1:
                raise ValueError(
                    f"layout counts must be positive integers, got {layout}")
            if spacing <= 0:
                raise ValueError(f"spacing must be positive, got {spacing}")
            self.layout = (int(nx), int(ny), float(spacing))
            self._element_positions = self._expand_layout()

    def _expand_layout(self) -> np.ndarray:
        """Expand the rectangular layout along two in-plane axes."""
        nx, ny, spacing = self.layout
        axis1, axis2 = self._in_plane_axes()
        offsets = []
        for i in range(nx):
            for j in range(ny):
                offsets.append((i - (nx - 1) / 2.0) * spacing * axis1
                               + (j - (ny - 1) / 2.0) * spacing * axis2)
        return self.center + np.stack(offsets, axis=0)

    def _in_plane_axes(self) -> Tuple[np.ndarray, np.ndarray]:
        """Deterministic in-plane axes from the panel normal."""
        # Least-parallel coordinate axis, ties broken by axis order x, y, z.
        dots = np.abs(self.normal)
        axis = np.zeros(3)
        axis[int(np.argmin(dots))] = 1.0
        axis1 = np.cross(self.normal, axis)
        axis1 = axis1 / np.linalg.norm(axis1)
        axis2 = np.cross(self.normal, axis1)
        return axis1, axis2

    @property
    def element_positions(self) -> np.ndarray:
        """Element positions, shape ``[N, 3]``."""
        return self._element_positions

    @property
    def num_elements(self) -> int:
        """Number of elements ``N``."""
        return int(self._element_positions.shape[0])

    @property
    def in_plane_axes(self) -> Tuple[np.ndarray, np.ndarray]:
        """The two in-plane axes of the panel, shape ``[3]`` each.

        The same deterministic pair used to expand ``layout``: the first
        axis is the ``nx`` direction, the second the ``ny`` direction,
        both orthogonal to the normal and to each other. Useful to orient
        external geometry (e.g. an occluder box) with the panel.
        """
        return self._in_plane_axes()
