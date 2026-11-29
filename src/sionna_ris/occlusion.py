# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Occlusion: sphere mask criterion and externally supplied masks."""

from pathlib import Path
from typing import Protocol, Sequence, Union

import numpy as np


class Sphere:
    """A spherical occluder.

    Args:
        center: Sphere center, shape ``[3]``.
        radius: Sphere radius in meters, positive.
    """

    def __init__(self, center: Sequence[float], radius: float):
        self.center = np.asarray(center, dtype=np.float64)
        if self.center.shape != (3,):
            raise ValueError(
                f"center must have shape (3,), got {self.center.shape}")
        if radius <= 0:
            raise ValueError(f"radius must be positive, got {radius}")
        self.radius = float(radius)


class Mesh:
    """A mesh occluder: a wall, furniture, or any triangle surface.

    Two source forms:

    - A file path (``str`` or ``Path``) to a mesh file mitsuba can load
      (``.obj``, ``.ply``, ``.stl``, ...), e.g. ``Mesh("wall.obj")``.
    - A mitsuba shape dict describing one shape inline, e.g.
      ``Mesh({"type": "cube", "to_world": mi.ScalarTransform4f
      .translate([0, 5, 0]).scale([10, 0.1, 10])})``.

    Mesh occlusion is ray-traced, so it is only available through the
    ray-testing backend (``SionnaRTBackend``); ``mask_from_spheres``
    raises for it, and the free-space backend accepts meshes only as
    precomputed masks (:class:`ExternalMaskProvider`). Mitsuba is
    imported lazily by the provider, never at construction.

    Args:
        source: Mesh file path or mitsuba shape dict (must contain a
            ``"type"`` key naming the shape plugin).
    """

    def __init__(self, source: Union[str, Path, dict]):
        if isinstance(source, dict):
            if "type" not in source:
                raise ValueError(
                    f"mesh source dict must contain a 'type' key (the "
                    f"mitsuba shape plugin name, e.g. 'cube'), got keys "
                    f"{sorted(source)}")
        elif isinstance(source, (str, Path)):
            if not Path(source).is_file():
                raise ValueError(
                    f"mesh source must be an existing file, got "
                    f"{type(source).__name__} that does not exist: "
                    f"{source}")
        else:
            raise ValueError(
                f"mesh source must be a file path (str or Path) or a "
                f"mitsuba dict with a 'type' key, got "
                f"{type(source).__name__}")
        self.source = source


def mask_from_spheres(from_pts: np.ndarray,
                      to_pts: np.ndarray,
                      spheres: Sequence[Union[Sphere, Mesh]]) -> np.ndarray:
    """Occlusion mask between two point sets against spherical occluders.

    The criterion is the point-to-segment distance: a leg is blocked when
    any sphere's center lies closer than its radius to the segment, which
    is exactly the analytic occlusion criterion used by the golden fixture
    (``occlusion.py`` in the reference project).

    Args:
        from_pts: Leg start points, shape ``[A, 3]``.
        to_pts: Leg end points, shape ``[B, 3]``.
        spheres: Occluders; an empty sequence leaves all legs open.

    Returns:
        Mask of shape ``[A, B]``: 1.0 open, 0.0 blocked.

    Raises:
        ValueError: If ``spheres`` contains a :class:`Mesh`. Mesh
            occlusion needs ray tracing, which this criterion does not
            do; the capability asymmetry between the two backends is
            deliberate (spec D9).
    """
    for occluder in spheres:
        if isinstance(occluder, Mesh):
            raise ValueError(
                "mesh occlusion needs ray tracing: use SionnaRTBackend, "
                "or supply masks through ExternalMaskProvider "
                "(the free-space backend supports spherical occluders "
                "and external masks only)")
    from_pts = np.asarray(from_pts, dtype=np.float64)
    to_pts = np.asarray(to_pts, dtype=np.float64)
    mask = np.ones((from_pts.shape[0], to_pts.shape[0]), dtype=np.float64)
    for sphere in spheres:
        seg = to_pts[None, :, :] - from_pts[:, None, :]          # [A,B,3]
        length = np.linalg.norm(seg, axis=-1)                    # [A,B]
        # Projection parameter of the sphere center onto each leg,
        # clamped to the segment (not the infinite line).
        to_center = sphere.center[None, :] - from_pts                # [A,3]
        t = np.einsum("abc,ac->ab", seg, to_center) / (length ** 2 + 1e-300)
        t = np.clip(t, 0.0, 1.0)
        closest = from_pts[:, None, :] + t[..., None] * seg      # [A,B,3]
        dist = np.linalg.norm(closest - sphere.center, axis=-1)  # [A,B]
        mask[dist < sphere.radius] = 0.0
    return mask


class OcclusionProvider(Protocol):
    """Per-leg occlusion provider.

    Called once per leg with the leg's endpoints and the occluder set;
    returns a mask of shape ``[A, B]`` (1.0 open, 0.0 blocked).
    """

    def __call__(self, from_pts: np.ndarray, to_pts: np.ndarray,
                 occluders: Sequence[Union[Sphere, Mesh]]) -> np.ndarray:
        ...


class ExternalMaskProvider:
    """Precomputed occlusion masks supplied by the application.

    Holds one mask per leg direction: ``tx`` for the TX-to-element legs
    (shape ``[A, N]``) and ``rx`` for the element-to-RX legs
    (shape ``[N, B]``).

    Args:
        masks: Dict with keys ``"tx"`` and ``"rx"``.
    """

    def __init__(self, masks: dict):
        if set(masks) != {"tx", "rx"}:
            raise ValueError(
                f"masks must have exactly keys 'tx' and 'rx', "
                f"got {sorted(masks)}")
        tx = np.asarray(masks["tx"], dtype=np.float64)
        rx = np.asarray(masks["rx"], dtype=np.float64)
        if tx.ndim != 2 or rx.ndim != 2:
            raise ValueError("tx and rx masks must be 2-D")
        if tx.shape[1] != rx.shape[0]:
            raise ValueError(
                f"element dimension mismatch: tx {tx.shape} vs rx {rx.shape}")
        self._tx = tx
        self._rx = rx

    @property
    def tx_mask(self) -> np.ndarray:
        """TX-to-element mask, shape ``[A, N]``."""
        return self._tx

    @property
    def rx_mask(self) -> np.ndarray:
        """Element-to-RX mask, shape ``[N, B]``."""
        return self._rx
