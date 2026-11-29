# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the sionna-rt backend.

The occlusion provider runs mitsuba ``ray_test`` against spherical
occluders; the degenerate test pins it to the numpy point-to-segment
criterion. The non-RIS extraction test needs sionna-rt (the ``sionna``
extra) and is skipped without it.
"""

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")

from sionna_ris.backend.free_space import FreeSpaceBackend
from sionna_ris.backend.sionna_rt import SionnaRTBackend
from sionna_ris.occlusion import Sphere
from sionna_ris.panel import PanelSpec

try:  # CUDA when available (sionna-rt needs it); scalar otherwise.
    # A CUDA-enabled mitsuba build raises RuntimeError when no GPU is
    # present and ImportError when the CUDA backend cannot initialize at
    # all (e.g. a Linux CI runner); both fall back to the scalar variant.
    mi.set_variant("cuda_ad_mono_polarized")
except (RuntimeError, ImportError):
    mi.set_variant("scalar_rgb")


_PATH_SOLVER_OK = None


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


def _path_solver_works():
    """Cached probe: can sionna-rt's PathSolver run in this environment?

    On runners with neither CUDA nor a working scalar/LLVM drjit backend
    (e.g. plain ubuntu-latest), sionna-rt raises deep inside drjit. The
    two non_ris_paths tests skip there; the ray_test tests still run.
    """
    global _PATH_SOLVER_OK
    if _PATH_SOLVER_OK is None:
        try:
            sionna_rt = __import__("sionna.rt", fromlist=["PathSolver"])
            scene = sionna_rt.Scene()
            scene.tx_array = sionna_rt.PlanarArray(
                num_rows=1, num_cols=1, pattern="iso", polarization="V")
            scene.rx_array = sionna_rt.PlanarArray(
                num_rows=1, num_cols=1, pattern="iso", polarization="V")
            scene.add(sionna_rt.Transmitter("tx", position=[0, 0, 0],
                                            power_dbm=0))
            scene.add(sionna_rt.Receiver("rx", position=[5, 0, 0]))
            sionna_rt.PathSolver()(
                scene, max_depth=1, samples_per_src=1, los=True,
                specular_reflection=False, diffuse_reflection=False,
                refraction=False, diffraction=False, seed=1)
            _PATH_SOLVER_OK = True
        except (ImportError, RuntimeError, TypeError):
            _PATH_SOLVER_OK = False
    return _PATH_SOLVER_OK


def test_degenerate_matches_free_space():
    # 退化对拍：同一组球遮挡体，numpy 判据 vs ray_test 判据应一致
    tx = np.array([[0.0, 0, 0]]); rx = np.array([[0.0, 10, 0]])
    panel = PanelSpec(center=[0.0, 5, 0], normal=[0, 1, 0], layout=(1, 1, 1.0))
    spheres = [Sphere([0.0, 2.5, 0], 0.5)]   # 只挡 tx 腿
    fs = FreeSpaceBackend().per_element_channels(tx, rx, panel, 0.01,
                                                 occluders=spheres)
    sr = SionnaRTBackend().per_element_channels(tx, rx, panel, 0.01,
                                                occluders=spheres)
    assert np.allclose(fs.h_tx, sr.h_tx, atol=1e-12)   # 两边都置零
    assert np.allclose(fs.h_rx, sr.h_rx, atol=1e-12)   # 两边都不掩码，且相等
    assert sr.h_tx[0, 0] == 0 and fs.h_tx[0, 0] == 0
    assert abs(sr.h_rx[0, 0]) > 0
    # 无遮挡体：两后端几何完全一致（非零）
    fs_open = FreeSpaceBackend().per_element_channels(tx, rx, panel, 0.01)
    sr_open = SionnaRTBackend().per_element_channels(tx, rx, panel, 0.01)
    assert np.allclose(fs_open.h_tx, sr_open.h_tx, atol=1e-12)
    assert np.allclose(fs_open.h_rx, sr_open.h_rx, atol=1e-12)
    assert abs(sr_open.h_tx[0, 0]) > 0


def test_ray_test_masks_blocked_leg():
    tx = np.array([[0.0, 0, 0]]); rx = np.array([[0.0, 10, 0]])
    panel = PanelSpec(center=[0.0, 5, 0], normal=[0, 1, 0], layout=(1, 1, 1.0))
    be = SionnaRTBackend()
    free = be.per_element_channels(tx, rx, panel, 0.01)
    blocked = be.per_element_channels(tx, rx, panel, 0.01,
                                      occluders=[Sphere([0.0, 2.5, 0], 0.5)])
    assert abs(free.h_tx[0, 0]) > 0 and blocked.h_tx[0, 0] == 0
    assert blocked.h_rx[0, 0] != 0


def test_ray_test_provider_matches_numpy_criterion():
    from sionna_ris.backend.sionna_rt import RayTestProvider
    from sionna_ris.occlusion import mask_from_spheres

    spheres = [Sphere([0.0, 2.5, 0], 0.5)]
    provider = RayTestProvider(spheres)
    a = np.array([[0.0, 0, 0], [5.0, 0, 0]])
    b = np.array([[0.0, 5, 0], [6.0, 0, 0]])
    mask = provider(a, b, None)
    assert mask.shape == (2, 2)
    assert mask[0, 0] == 0    # (0,0,0)->(0,5,0) 穿过球心，被挡
    assert mask[0, 1] == 1    # 沿 x 轴，到球心距离 >= 2.5
    assert mask[1, 0] == 1    # 最近距离 1.77 > 0.5
    assert mask[1, 1] == 1
    # 与 numpy 判据逐项一致
    assert np.array_equal(mask, mask_from_spheres(a, b, spheres))


def test_non_ris_paths_extracted():
    sionna_rt = _import_sionna_rt()
    if not _path_solver_works():
        pytest.skip("sionna-rt PathSolver unavailable in this environment")
    scene = sionna_rt.Scene()
    scene.tx_array = sionna_rt.PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
    scene.rx_array = sionna_rt.PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
    scene.add(sionna_rt.Transmitter("tx", position=[0, 0, 0], power_dbm=0))
    scene.add(sionna_rt.Receiver("rx", position=[5, 0, 0]))
    be = SionnaRTBackend(scene=scene)
    comp = be.non_ris_paths("tx", "rx")
    assert "a" in comp and "tau" in comp and "doppler" in comp
    assert comp["a"].size >= 1
    # LOS 时延 = 5 m / c
    assert np.isclose(comp["tau"].min(), 5.0 / 299_792_458.0, rtol=1e-3)


def test_non_ris_paths_module_convention():
    # Review Focus #4 的边界：sionna 的 a 是纯幅度（LOS 处为实数，
    # |a|=1/(4πd)），全信道相位在 tau：a·e^{-j2πfτ}。模块约定 e^{+jkd}
    # 是共轭相位：a·e^{+j2πfτ}。两者幅度差一个正实标定常数。
    sionna_rt = _import_sionna_rt()
    if not _path_solver_works():
        pytest.skip("sionna-rt PathSolver unavailable in this environment")
    from sionna_ris.geometry import free_space_channel

    wavelength = 1.0                       # λ=1 m，相位不卷绕
    scene = sionna_rt.Scene()
    scene.frequency = 299_792_458.0 / wavelength
    scene.tx_array = sionna_rt.PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
    scene.rx_array = sionna_rt.PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
    scene.add(sionna_rt.Transmitter("tx", position=[0, 0, 0], power_dbm=0))
    scene.add(sionna_rt.Receiver("rx", position=[0.25, 0, 0]))
    be = SionnaRTBackend(scene=scene)
    comp_sionna = be.non_ris_paths("tx", "rx")
    a_raw = comp_sionna["a"][0, 0, 0]
    a_module = be.non_ris_paths("tx", "rx", convention="module")["a"][0, 0, 0]
    h = free_space_channel(np.array([[0.0, 0, 0]]),
                           np.array([[0.25, 0, 0]]), wavelength)[0, 0]
    # 幅度：LOS 的 a 为实数，|a| = 1/(4πd) = K·|h|（K=1/(4π) 正实数）
    assert abs(a_raw.imag) < 1e-6 * abs(a_raw)
    assert np.isclose(a_raw.real / abs(h), 1.0 / (4.0 * np.pi), rtol=1e-3)
    # 相位：module 约定 = K·h（共轭边界转换），K 为正实数
    k = a_module / h
    assert abs(k.imag) < 1e-4 * abs(k) and k.real > 0
    with pytest.raises(ValueError):
        be.non_ris_paths("tx", "rx", convention="bogus")
