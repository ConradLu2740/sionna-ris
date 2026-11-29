# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Sionna-rt scene helpers: RIS panels as occluders in a scene.

Per the module design (D10), a RIS panel enters a sionna-rt scene only
as an occluder: geometry that rays must not cross, never a tracked
reflection surface. The per-element RIS channels stay with the module
(:class:`~sionna_ris.backend.sionna_rt.SionnaRTBackend`), and occlusion
for those channels stays with the explicit ``occluders`` argument of the
backend. This module is a convenience for applications that also want
the panel to block sionna's own ray tests (``ray_test``, PathSolver
traces): :func:`add_ris_panel` wraps one panel as an oriented box,
:func:`build_scene` wraps a whole scene.

Walls, furniture, transmitters and receivers are left to the
application.
"""

from typing import Sequence

import numpy as np

from sionna_ris.panel import PanelSpec


def _import_mitsuba():
    """Import mitsuba with an actionable error when it is missing."""
    # Imported lazily on purpose: mitsuba is an optional dependency (the
    # sionna extra), and importing this module must not require it.
    # pylint: disable=import-outside-toplevel
    try:
        import mitsuba as mi
    except ImportError as exc:
        raise RuntimeError(
            "The scene helpers need mitsuba; install the sionna extra "
            "(pip install 'sionna-ris[sionna]')") from exc
    return mi


def _import_sionna_rt():
    """Import sionna.rt with an actionable error when it is missing."""
    # Imported lazily on purpose: sionna-rt is an optional dependency
    # (the sionna extra), and importing this module must not require it.
    # pylint: disable=import-outside-toplevel
    try:
        import sionna.rt as sionna_rt
        return sionna_rt
    except ImportError as exc:
        raise RuntimeError(
            "The scene helpers need sionna-rt; install the sionna extra "
            "(pip install 'sionna-ris[sionna]')") from exc


def _panel_box(panel: PanelSpec, thickness: float):
    """Oriented box covering every element of ``panel``.

    The box frame is the panel frame: local x is the panel's first
    in-plane axis, local y the second, local z the panel normal. The box
    extents are the element coordinate ranges along those axes, each
    floored at ``thickness`` so that collinear or single-element panels
    (a zero extent along one or two in-plane axes) still yield a solid
    occluder.

    Args:
        panel: Panel whose elements define the box.
        thickness: Minimum extent along every box axis, in meters.

    Returns:
        ``(center, axes, dims)``: box center (shape ``[3]``), the three
        box axes as columns of a ``[3, 3]`` matrix, and the box extents
        along them (shape ``[3]``).
    """
    positions = np.asarray(panel.element_positions, dtype=np.float64)
    axis1, axis2 = panel.in_plane_axes
    axes = np.stack([axis1, axis2, panel.normal], axis=1)        # [3,3]
    base = 0.5 * (positions.min(axis=0) + positions.max(axis=0))
    coords = (positions - base) @ axes                            # [N,3]
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    dims = np.maximum(hi - lo, float(thickness))
    center = base + 0.5 * (lo + hi) @ axes.T
    return center, axes, dims


def add_ris_panel(scene,
                  panel: PanelSpec,
                  name: str = "ris",
                  thickness: float = 0.01):
    """Add one RIS panel to a sionna-rt scene as an occluder.

    The panel becomes a box oriented with the panel plane, covering every
    element position (D10: occluder, not a tracked reflection surface,
    so it contributes no paths of its own). The radio material is
    deliberately neutral (unit relative permittivity, zero
    conductivity): rays are blocked, nothing is reflected.

    Args:
        scene: Sionna-rt scene to extend.
        panel: Panel whose elements define the box.
        name: Scene object name; must be unused in the scene.
        thickness: Box extent along the panel normal and minimum extent
            along the two in-plane axes, in meters. A zero extent along
            an axis would collapse the box and disable occlusion, so it
            is floored here.

    Returns:
        The :class:`sionna.rt.SceneObject` added to the scene.

    Raises:
        ValueError: If ``thickness`` is not positive.
    """
    if thickness <= 0:
        raise ValueError(f"thickness must be positive, got {thickness}")
    mi = _import_mitsuba()
    sionna_rt = _import_sionna_rt()
    center, axes, dims = _panel_box(panel, thickness)
    rotation = np.eye(4)
    rotation[:3, :3] = axes
    # mitsuba's cube spans [-1,1]^3, so the scale is half the extent.
    to_world = (mi.ScalarTransform4f.translate(
                    [float(c) for c in center])
                @ mi.ScalarTransform4f(rotation.astype(np.float32))
                @ mi.ScalarTransform4f.scale(
                    [0.5 * float(d) for d in dims]))
    mesh = mi.load_dict({"type": "cube", "to_world": to_world})
    obj = sionna_rt.SceneObject(
        mi_mesh=mesh, name=name,
        radio_material=sionna_rt.RadioMaterial(f"{name}-mat", 1.0))
    scene.edit(add=obj)
    return obj


def build_scene(panels: Sequence[PanelSpec], frequency: float):
    """Build a sionna-rt scene with RIS panels as occluders.

    Thin convenience: creates the scene, sets the carrier frequency and
    adds every panel through :func:`add_ris_panel`, named ``ris-0``,
    ``ris-1``, ... in order. Walls, furniture, transmitters and
    receivers are left to the application.

    Args:
        panels: Panels to add as occluders.
        frequency: Carrier frequency in Hz, must be positive.

    Returns:
        The sionna-rt scene.
    """
    sionna_rt = _import_sionna_rt()
    scene = sionna_rt.Scene()
    scene.frequency = float(frequency)
    for i, panel in enumerate(panels):
        add_ris_panel(scene, panel, name=f"ris-{i}")
    return scene
