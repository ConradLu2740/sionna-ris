# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for PanelSpec: layout derivation, explicit positions, validation."""

import numpy as np
import pytest

from sionna_ris.panel import PanelSpec


def test_layout_positions_axis_aligned():
    # 法向 +y，4x4 间距 0.1：16 个点，x/z 跨度 [-0.15, 0.15]
    spec = PanelSpec(center=[1.0, 2.0, 1.5], normal=[0, 1, 0], layout=(4, 4, 0.1))
    pos = spec.element_positions
    assert pos.shape == (16, 3)
    assert np.allclose(pos[:, 1], 2.0)
    assert pos[:, 0].min() == pytest.approx(0.85) and pos[:, 0].max() == pytest.approx(1.15)
    assert pos[:, 2].min() == pytest.approx(1.35) and pos[:, 2].max() == pytest.approx(1.65)


def test_layout_positions_rotated():
    # Review Focus #1：法向绕 z 转 90 度，同样的 layout 得到旋转后的位置
    spec = PanelSpec(center=[0, 0, 0], normal=[1, 0, 0], layout=(2, 1, 0.5))
    pos = spec.element_positions
    assert np.allclose(np.linalg.norm(pos, axis=1), 0.25)


def test_explicit_positions_passthrough():
    pos_in = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    spec = PanelSpec(center=[0, 0, 0], normal=[0, 1, 0], positions=pos_in)
    assert np.array_equal(spec.element_positions, pos_in)


def test_validation_errors():
    with pytest.raises(ValueError):  # layout 与 positions 同时给
        PanelSpec(center=[0, 0, 0], normal=[0, 1, 0], layout=(2, 2, 0.1),
                  positions=np.zeros((2, 3)))
    with pytest.raises(ValueError):  # 都不给
        PanelSpec(center=[0, 0, 0], normal=[0, 1, 0])
    with pytest.raises(ValueError):  # 零间距
        PanelSpec(center=[0, 0, 0], normal=[0, 1, 0], layout=(2, 2, 0.0))
    with pytest.raises(ValueError):  # 法向未归一
        PanelSpec(center=[0, 0, 0], normal=[0, 2, 0], layout=(2, 2, 0.1))


def test_element_factor_must_be_callable_or_none():
    with pytest.raises(ValueError):  # element_factor 不可调用
        PanelSpec(center=[0, 0, 0], normal=[0, 1, 0], layout=(2, 2, 0.1),
                  element_factor="isotropic")
    spec = PanelSpec(center=[0, 0, 0], normal=[0, 1, 0], layout=(2, 2, 0.1),
                     element_factor=lambda k_in, k_out: 1.0)
    assert callable(spec.element_factor)


def test_non_unit_normal_is_normalized():
    # 近似单位法向（rtol 1e-5 内）按单位向量使用，阵元位置与精确单位一致
    p_approx = PanelSpec(center=[0.5, 1, 0], normal=[0, 1.000001, 0],
                         layout=(2, 2, 1.0))
    p_exact = PanelSpec(center=[0.5, 1, 0], normal=[0, 1.0, 0],
                        layout=(2, 2, 1.0))
    assert np.allclose(p_approx.element_positions, p_exact.element_positions)
