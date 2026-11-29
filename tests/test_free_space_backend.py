# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the free-space backend."""

import numpy as np
import pytest

from sionna_ris.backend.free_space import FreeSpaceBackend
from sionna_ris.occlusion import ExternalMaskProvider, Sphere
from sionna_ris.panel import PanelSpec


def test_end_to_end_hand_computed():
    tx = np.array([[0.0, 0, 0], [2.0, 0, 0]])
    panel = PanelSpec(center=[1.0, 1, 0], normal=[0, 1, 0], layout=(2, 1, 1.0))
    rx = np.array([[1.0, 3, 0]])
    be = FreeSpaceBackend()
    ch = be.per_element_channels(tx, rx, panel, wavelength=0.01)
    assert ch.h_tx.shape == (2, 2) and ch.h_rx.shape == (2, 1)
    # 手算：阵元0 在 [1,1,0.5]，tx0 [0,0,0] 到它 d=sqrt(1+1+0.25)=1.5
    d = np.sqrt(1.0 + 1.0 + 0.25)
    assert np.isclose(abs(ch.h_tx[0, 0]), 1.0 / d)
    # 阵元位置集合等于面板推导（中心 + 面内轴展开）
    assert np.allclose(np.sort(ch.element_points[:, 2]), [-0.5, 0.5])


def test_sphere_occluder_zeros_leg():
    # 遮挡体挡在 tx0 与阵元0 之间
    tx = np.array([[0.0, 0, 0]]); panel = PanelSpec(center=[0.0, 5, 0], normal=[0, 1, 0],
                                                    layout=(1, 1, 1.0))
    rx = np.array([[0.0, 10, 0]])
    be = FreeSpaceBackend()
    ch_free = be.per_element_channels(tx, rx, panel, 0.01)
    ch_blocked = be.per_element_channels(tx, rx, panel, 0.01,
                                         occluders=[Sphere([0.0, 2.5, 0], 0.5)])
    assert abs(ch_free.h_tx[0, 0]) > 0 and ch_blocked.h_tx[0, 0] == 0
    #  element->rx 腿不被这个球挡（球心到该线段距离 2.5 > 0.5）
    assert ch_blocked.h_rx[0, 0] != 0


def test_external_mask_provider_path():
    tx = np.array([[0.0, 0, 0]]); panel = PanelSpec(center=[0.0, 5, 0], normal=[0, 1, 0],
                                                    layout=(1, 1, 1.0))
    rx = np.array([[0.0, 10, 0]])
    be = FreeSpaceBackend()
    prov = ExternalMaskProvider({"tx": np.zeros((1, 1)), "rx": np.ones((1, 1))})
    ch = be.per_element_channels(tx, rx, panel, 0.01, occluders=prov)
    assert ch.h_tx[0, 0] == 0 and ch.h_rx[0, 0] != 0


def test_rotated_panel_end_to_end():
    # Review Focus #1：同中心不同法向 -> 阵元位置与端到端信道都不同
    tx = np.array([[0.0, 0, 0]]); rx = np.array([[1.0, 0, 0]])
    p_axis = PanelSpec(center=[0.5, 1, 0], normal=[0, 1, 0], layout=(2, 2, 1.0))
    p_rot = PanelSpec(center=[0.5, 1, 0], normal=[1, 0, 0], layout=(2, 2, 1.0))
    be = FreeSpaceBackend()
    h1 = be.per_element_channels(tx, rx, p_axis, 0.01).h_tx
    h2 = be.per_element_channels(tx, rx, p_rot, 0.01).h_tx
    assert not np.allclose(h1, h2)
    # 对照：阵元位置集合本身不同（y 坐标分布不同）
    assert not np.allclose(np.sort(p_axis.element_positions[:, 1]),
                           np.sort(p_rot.element_positions[:, 1]))


def test_building_blocks_match_composed():
    # tx_to_elements / elements_to_rx 与 per_element_channels 一致
    rng = np.random.default_rng(3)
    tx = rng.normal(size=(4, 3)); rx = rng.normal(size=(3, 3))
    panel = PanelSpec(center=[0, 0, 0], normal=[0, 0, 1], layout=(3, 2, 0.2))
    be = FreeSpaceBackend()
    ch = be.per_element_channels(tx, rx, panel, 0.01)
    assert np.allclose(be.tx_to_elements(tx, panel, 0.01), ch.h_tx)
    assert np.allclose(be.elements_to_rx(rx, panel, 0.01), ch.h_rx)
