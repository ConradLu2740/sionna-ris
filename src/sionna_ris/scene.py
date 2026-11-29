# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Sionna-rt scene helpers: RIS panels and spheres as occluders in a scene.

Per the module design (D10), a RIS panel enters a sionna-rt scene only
as an occluder: geometry that rays must not cross, never a tracked
reflection surface. The per-element RIS channels stay with the module
(:class:`~sionna_ris.backend.sionna_rt.SionnaRTBackend`), and occlusion
for those channels stays with the explicit ``occluders`` argument of the
backend. This module is a convenience for applications that also want
the panel to block sionna's own ray tests (``ray_test``, PathSolver
traces): :func:`add_ris_panel` wraps one panel as an oriented box,
:func:`add_sphere_occluder` wraps one sphere as a tessellated mesh,
:func:`build_scene` wraps a whole scene.

Walls, furniture, transmitters and receivers are left to the
application.
"""

from typing import Sequence

import numpy as np

from sionna_ris.occlusion import Sphere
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


def _uv_sphere_mesh(mi, center, radius):
    """Tessellated UV sphere as a mitsuba mesh.

    Mitsuba's ``SceneObject`` accepts triangle meshes only, so the
    analytic ``sphere`` shape is tessellated here: latitude rings
    between the two poles, longitudes evenly spaced around each ring.
    Faces wind outward; the mesh is closed, and its bounding box is
    exactly ``center +/- radius`` along every axis.

    Args:
        mi: The mitsuba module (imported lazily by the caller).
        center: Sphere center, shape ``[3]``.
        radius: Sphere radius in meters, positive.

    Returns:
        The mitsuba ``Mesh``.
    """
    center = np.asarray(center, dtype=np.float64)
    n_phi, n_theta = 32, 16
    theta = np.pi * np.arange(1, n_theta) / n_theta
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    sin_p, cos_p = np.sin(phi), np.cos(phi)
    # Ring vertices, rows = latitude (poles excluded), cols = longitude.
    rings = np.stack([sin_t[:, None] * cos_p[None, :],
                      sin_t[:, None] * sin_p[None, :],
                      np.repeat(cos_t, n_phi).reshape(-1, n_phi)],
                     axis=-1).reshape(-1, 3)
    vertices = np.concatenate([
        (center + radius * np.array([0.0, 0.0, 1.0]))[None, :],
        center + radius * rings,
        (center + radius * np.array([0.0, 0.0, -1.0]))[None, :]])
    # Vertex index of ring r (1..n_theta-1), longitude j: 1+(r-1)*n_phi+j.
    lon = np.arange(n_phi)
    lon_next = (lon + 1) % n_phi
    caps = np.stack([np.full(n_phi, 0), 1 + lon, 1 + lon_next], axis=1)
    r = np.arange(1, n_theta - 1)[:, None]                 # [R, 1]
    upper = 1 + (r - 1) * n_phi + lon[None, :]             # [R, n_phi]
    lower = 1 + r * n_phi + lon[None, :]
    upper_next = 1 + (r - 1) * n_phi + lon_next[None, :]
    lower_next = 1 + r * n_phi + lon_next[None, :]
    bands = np.concatenate([
        np.stack([upper, lower_next, upper_next], axis=-1),
        np.stack([upper, lower, lower_next], axis=-1)],
        axis=0).reshape(-1, 3)
    south = np.full(n_phi, 1 + (n_theta - 1) * n_phi)
    tail = 1 + (n_theta - 2) * n_phi + lon
    caps2 = np.stack([tail, south, 1 + (n_theta - 2) * n_phi + lon_next],
                     axis=1)
    faces = np.concatenate([caps, bands, caps2]).astype(np.uint32)
    mesh = mi.Mesh("sphere", vertices.shape[0], faces.shape[0])
    params = mi.traverse(mesh)
    params["vertex_positions"] = vertices.astype(np.float32).ravel()
    params["faces"] = faces.ravel()
    params.update()
    mesh.initialize()
    return mesh


def add_sphere_occluder(scene, sphere: Sphere, name: str = "sphere"):
    """Add one spherical occluder to a sionna-rt scene.

    The sphere becomes a tessellated mesh (mitsuba's ``SceneObject``
    accepts triangle meshes only) registered under ``name``, carrying
    the same neutral radio material as :func:`add_ris_panel` (unit
    relative permittivity, zero conductivity): rays are blocked,
    nothing is reflected (D10: occluder, not a tracked reflection
    surface).

    Args:
        scene: Sionna-rt scene to extend.
        sphere: Spherical occluder; its center and radius are validated
            by :class:`~sionna_ris.occlusion.Sphere` itself.
        name: Scene object name; must be unused in the scene.

    Returns:
        The :class:`sionna.rt.SceneObject` added to the scene.
    """
    mi = _import_mitsuba()
    sionna_rt = _import_sionna_rt()
    mesh = _uv_sphere_mesh(mi, sphere.center, sphere.radius)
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
