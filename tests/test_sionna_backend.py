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

try:  # CUDA when available (sionna-rt needs it); scalar otherwise
    mi.set_variant("cuda_ad_mono_polarized")
except RuntimeError:
    mi.set_variant("scalar_rgb")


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
    sionna_rt = pytest.importorskip("sionna.rt")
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
