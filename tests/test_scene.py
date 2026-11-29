# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the sionna-rt scene helpers.

``add_ris_panel`` wraps a panel as an oriented occluder box,
``add_sphere_occluder`` wraps a sphere as a tessellated occluder mesh,
and ``build_scene`` wraps a whole scene; all need mitsuba (shape
construction, ``ray_test``) and sionna-rt (``Scene``, ``SceneObject``).
On runners without a working drjit backend the file skips, with the same
gate as ``test_sionna_backend.py``.
"""

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")

from sionna_ris.occlusion import Sphere
from sionna_ris.panel import PanelSpec
from sionna_ris.scene import add_ris_panel, add_sphere_occluder, build_scene

try:  # CUDA when available (sionna-rt needs it); scalar otherwise.
    # A CUDA-enabled mitsuba build raises RuntimeError when no GPU is
    # present and ImportError when the CUDA backend cannot initialize at
    # all (e.g. a Linux CI runner); both fall back to the scalar variant.
    mi.set_variant("cuda_ad_mono_polarized")
except (RuntimeError, ImportError):
    mi.set_variant("scalar_rgb")

FREQUENCY = 299_792_458.0 / 0.01        # lambda = 1 cm

_SCENE_OK = None


def _import_sionna_rt():
    """Import sionna.rt, skipping the test when the environment cannot.

    On runners without a working drjit backend, importing sionna.rt itself
    raises (TypeError from drjit on plain ubuntu-latest); that is an
    environment limitation, not a module failure.
    """
    try:
        import sionna.rt as sionna_rt
        return sionna_rt
    except (ImportError, RuntimeError, TypeError) as exc:
        pytest.skip(f"sionna.rt unavailable in this environment: {exc}")


def _require_scene():
    """Skip unless this environment can build a scene and ray-test it.

    Cached probe: on runners with neither CUDA nor a working scalar/LLVM
    drjit backend, constructing the sionna-rt scene (or its mitsuba
    ``ray_test``) fails deep inside drjit; the scene tests skip there.
    """
    global _SCENE_OK
    if _SCENE_OK is None:
        try:
            scene = build_scene([_panel()], FREQUENCY)
            assert _ray_blocked(scene, [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                                2.0)
            _SCENE_OK = True
        except (ImportError, RuntimeError, TypeError):
            _SCENE_OK = False
    if not _SCENE_OK:
        pytest.skip("sionna-rt scene pipeline unavailable in this "
                    "environment")


def _panel():
    """A 4x4 panel centered on the origin, normal +z."""
    return PanelSpec(center=[0.0, 0.0, 0.0], normal=[0.0, 0.0, 1.0],
                     layout=(4, 4, 0.1))


def _sphere():
    """A spherical occluder centered at [1, 2, 3] with radius 0.5."""
    return Sphere(center=[1.0, 2.0, 3.0], radius=0.5)


def _new_scene():
    """A bare sionna-rt scene (no devices) at the demo frequency."""
    sionna_rt = _import_sionna_rt()
    scene = sionna_rt.Scene()
    scene.frequency = FREQUENCY
    return scene


def _ray_blocked(scene, origin, direction, maxt):
    """True if a ray from ``origin`` along ``direction`` hits a shape.

    Same construction as ``RayTestProvider``: ``maxt`` is the ray
    parameter along the normalized direction, i.e. the world distance.
    """
    origin = np.asarray(origin, dtype=np.float32)
    direction = np.asarray(direction, dtype=np.float32)
    direction = direction / np.linalg.norm(direction)
    ray = mi.Ray3f(mi.Point3f(origin), mi.Vector3f(direction))
    ray.maxt = float(maxt)
    return bool(np.asarray(scene.mi_scene.ray_test(ray)).reshape(-1)[0])


def _box_vertices(obj):
    """Vertex positions of a scene object's mesh, shape ``[V, 3]``."""
    import drjit as dr
    pts = dr.unravel(mi.Point3f, obj.mi_mesh.vertex_positions_buffer())
    return np.asarray(pts.numpy()).T


def test_add_ris_panel_registers_object():
    _require_scene()
    scene = _new_scene()
    obj = add_ris_panel(scene, _panel())
    assert obj is scene.objects["ris"]
    assert obj.name == "ris"
    # 面内紧贴阵元包络，法向半个 thickness 的半厚度
    pos = _panel().element_positions
    box_min = np.asarray(obj.mi_mesh.bbox().min)
    box_max = np.asarray(obj.mi_mesh.bbox().max)
    assert np.allclose(box_min[:2], pos.min(axis=0)[:2], atol=1e-6)
    assert np.allclose(box_max[:2], pos.max(axis=0)[:2], atol=1e-6)
    assert np.isclose(box_max[2] - box_min[2], 0.01, atol=1e-6)


def test_add_ris_panel_orients_with_panel_frame():
    # 非轴对齐法向：box 随面板定向——沿法向的跨度就是 thickness，
    # 沿两个面内轴是阵元包络，且全部阵元仍在 box 里
    _require_scene()
    normal = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    panel = PanelSpec(center=[1.0, -2.0, 0.5], normal=normal,
                      layout=(3, 2, 0.2))
    scene = _new_scene()
    obj = add_ris_panel(scene, panel, name="tilted")
    verts = _box_vertices(obj)
    axis1, axis2 = panel.in_plane_axes
    assert np.isclose(np.ptp(verts @ panel.normal), 0.01, atol=1e-6)
    assert np.isclose(np.ptp(verts @ axis1), 0.4, atol=1e-6)
    assert np.isclose(np.ptp(verts @ axis2), 0.2, atol=1e-6)
    pos = panel.element_positions
    assert np.all(verts.min(axis=0) <= pos.min(axis=0) + 1e-6)
    assert np.all(verts.max(axis=0) >= pos.max(axis=0) - 1e-6)
    # 沿法向穿面板被挡，面内偏离阵元包络不挡
    center = panel.center
    assert _ray_blocked(scene, center - 2.0 * normal, normal, 4.0)
    off = center - 2.0 * normal + 0.5 * axis1     # 偏出面内跨度 0.4
    assert not _ray_blocked(scene, off, normal, 4.0)


def test_panel_box_blocks_crossing_rays():
    # 穿面板的射线被挡，偏离阵元包络的不挡（ray_test 几何语义）
    _require_scene()
    scene = _new_scene()
    add_ris_panel(scene, _panel(), name="ris")
    assert _ray_blocked(scene, [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0)
    assert not _ray_blocked(scene, [-1.0, 0.5, 0.0], [1.0, 0.0, 0.0], 2.0)
    assert _ray_blocked(scene, [0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 2.0)
    assert not _ray_blocked(scene, [0.5, 0.0, -1.0], [0.0, 0.0, 1.0], 2.0)


def test_build_scene_sets_frequency_and_panels():
    _require_scene()
    panels = [_panel(),
              PanelSpec(center=[5.0, 0.0, 0.0], normal=[1.0, 0.0, 0.0],
                        layout=(2, 2, 0.1))]
    scene = build_scene(panels, FREQUENCY)
    assert set(scene.objects) == {"ris-0", "ris-1"}
    assert np.isclose(float(np.asarray(scene.frequency).item()),
                      FREQUENCY)
    assert _ray_blocked(scene, [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0)


def test_add_ris_panel_rejects_duplicate_name():
    _require_scene()
    scene = _new_scene()
    add_ris_panel(scene, _panel())
    with pytest.raises(ValueError):
        add_ris_panel(scene, _panel())


def test_add_ris_panel_rejects_non_positive_thickness():
    scene = _new_scene()
    with pytest.raises(ValueError):
        add_ris_panel(scene, _panel(), thickness=0.0)


def test_add_sphere_occluder_registers_object():
    # 注册后 scene.objects[name] 可索引、名字正确，bbox 即 center±radius
    _require_scene()
    scene = _new_scene()
    obj = add_sphere_occluder(scene, _sphere())
    assert obj is scene.objects["sphere"]
    assert obj.name == "sphere"
    bbox_min = np.asarray(obj.mi_mesh.bbox().min)
    bbox_max = np.asarray(obj.mi_mesh.bbox().max)
    assert np.allclose(bbox_min, [0.5, 1.5, 2.5], atol=1e-6)
    assert np.allclose(bbox_max, [1.5, 2.5, 3.5], atol=1e-6)


def test_add_sphere_occluder_blocks_center_rays():
    # 穿球心的射线被挡，偏离球心超过半径的射线不被挡（ray_test 几何语义）
    _require_scene()
    scene = _new_scene()
    add_sphere_occluder(scene, _sphere())
    c = np.array([1.0, 2.0, 3.0])
    assert _ray_blocked(scene, c - [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0)
    assert not _ray_blocked(scene, c + [-1.0, 0.75, 0.0], [1.0, 0.0, 0.0],
                            2.0)
    assert _ray_blocked(scene, c - [0.4, 0.4, 0.4], [1.0, 1.0, 1.0], 1.4)
    assert not _ray_blocked(scene, c + [-1.0, -1.0, 0.75], [1.0, 1.0, 0.0],
                            3.0)


def test_add_sphere_occluder_rejects_duplicate_name():
    _require_scene()
    scene = _new_scene()
    add_sphere_occluder(scene, _sphere())
    with pytest.raises(ValueError):
        add_sphere_occluder(scene, _sphere())
