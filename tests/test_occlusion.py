# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for occlusion: sphere mask criterion and external mask provider."""

import numpy as np
import pytest

from sionna_ris.occlusion import (ExternalMaskProvider, Sphere,
                                  mask_from_spheres)


def test_mask_from_spheres_matches_point_segment_criterion():
    # 球心 (0,0,0) r=0.05；线段从 (-1,0,0) 到 (1,0,0) 穿过球心 -> 掩码 0
    a = np.array([[-1.0, 0, 0]]); b = np.array([[1.0, 0, 0]])
    m = mask_from_spheres(a, b, [Sphere([0, 0, 0], 0.05)])
    assert m.shape == (1, 1) and m[0, 0] == 0
    # 线段从 (0,1,0) 到 (1,1,0)，到球心距离 1 > 0.05 -> 掩码 1
    a2 = np.array([[0.0, 1, 0]]); b2 = np.array([[1.0, 1, 0]])
    assert mask_from_spheres(a2, b2, [Sphere([0, 0, 0], 0.05)])[0, 0] == 1
    # 无遮挡体 -> 全通
    assert mask_from_spheres(a2, b2, [])[0, 0] == 1
    # 线段端点之外的点不算遮挡（球在线段延长线上）
    a3 = np.array([[2.0, 0, 0]]); b3 = np.array([[3.0, 0, 0]])
    assert mask_from_spheres(a3, b3, [Sphere([0, 0, 0], 0.05)])[0, 0] == 1


def test_external_mask_provider_shapes():
    prov = ExternalMaskProvider({"tx": np.ones((3, 4)), "rx": np.ones((4, 5))})
    assert prov.tx_mask.shape == (3, 4) and prov.rx_mask.shape == (4, 5)


def test_mask_shape_mismatch_raises():
    # Review Focus #5：形状不匹配必须抛错，不许广播
    with pytest.raises(ValueError):
        ExternalMaskProvider({"tx": np.ones((3, 4)), "rx": np.ones((9, 5))})
    with pytest.raises(ValueError):  # 缺键
        ExternalMaskProvider({"tx": np.ones((3, 4))})
