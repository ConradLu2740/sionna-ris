# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the free-space backend."""

import numpy as np
import pytest

from sionna_ris.backend.free_space import FreeSpaceBackend
from sionna_ris.geometry import free_space_channel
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


def test_external_mask_shape_mismatch_raises():
    # Review Focus #5 的使用点：掩码形状和实际端点/阵元数不符必须抛错，
    # 不许 numpy 静默广播（广播会把该保留的链路也置零）。
    rng = np.random.default_rng(4)
    tx = rng.normal(size=(3, 3)); rx = rng.normal(size=(2, 3))
    panel = PanelSpec(center=[0, 0, 0], normal=[0, 0, 1], layout=(3, 2, 0.2))
    be = FreeSpaceBackend()
    wrong_tx = ExternalMaskProvider({"tx": np.ones((1, 6)), "rx": np.ones((6, 2))})
    with pytest.raises(ValueError):
        be.tx_to_elements(tx, panel, 0.01, occluders=wrong_tx)
    wrong_rx = ExternalMaskProvider({"tx": np.ones((3, 6)), "rx": np.ones((6, 5))})
    with pytest.raises(ValueError):
        be.elements_to_rx(rx, panel, 0.01, occluders=wrong_rx)


def test_element_factor_changes_channel():
    # element_factor 必须真被消费：方向图改变信道，默认（None）不变
    tx = np.array([[0.0, 0, 0]])
    layout = dict(center=[0.5, 1, 0], normal=[0, 1, 0], layout=(2, 1, 1.0))
    iso = PanelSpec(**layout)
    # 方向图：只让入射波从 +z 方向来的阵元辐射（向量化调用约定）
    directional = PanelSpec(
        **layout,
        element_factor=lambda k_in, k_out: np.where(k_in[..., 2] > 0, 1.0, 0.0))
    be = FreeSpaceBackend()
    h_iso = be.tx_to_elements(tx, iso, 0.01)
    h_dir = be.tx_to_elements(tx, directional, 0.01)
    assert not np.allclose(h_iso, h_dir)
    # 语义钉死：k_in = 端点->阵元 的单位向量。法向 +y 时 e1=-z，
    # 阵元0 在 z=+0.5（k_in z>0 -> 因子 1），阵元1 在 z=-0.5（因子 0）。
    assert h_dir[0, 0] != 0 and h_dir[0, 1] == 0
    # rx 腿同样消费
    rx = np.array([[1.0, 2, 0]])
    r_iso = be.elements_to_rx(rx, iso, 0.01)
    r_dir = be.elements_to_rx(rx, directional, 0.01)
    assert not np.allclose(r_iso, r_dir)


def _cosine_pattern(k_in, k_out):
    """Cosine pattern clipped at zero (incidence from behind kills)."""
    return np.clip(np.sum(k_in * _COSINE_NORMAL, axis=-1), 0.0, 1.0)


_COSINE_NORMAL = np.array([0.0, 1.0, 0.0])


def test_element_factor_rx_leg_per_leg():
    # rx 腿的 element_factor 逐腿施加，因子形状 [N, B] 与 h_rx 一致。
    # 旧实现把 (rx_points, element_positions) 的顺序传给
    # apply_element_factor，算出 [B, N] 的因子去乘 [N, B] 的 h：
    # N!=B 时广播失败，N=B 时因子被转置使用（见下一个测试）。
    layout = dict(center=[0.0, 1.0, 0.0], normal=[0, 1, 0],
                  layout=(2, 2, 0.5))                    # N = 4
    patterned = PanelSpec(**layout, element_factor=_cosine_pattern)
    rx = np.array([[0.5, 3.0, 0.5],                     # B = 3，面板正面
                   [-0.5, 3.0, -0.5],                   # 正面
                   [0.0, -1.0, 0.0]])                   # 背面（cos 裁零）
    be = FreeSpaceBackend()
    h_rx = be.elements_to_rx(rx, patterned, 0.01)
    assert h_rx.shape == (4, 3)
    # 逐腿复算：k_in = (rx - 阵元)/d（信号传播方向，阵元->端点）
    els = patterned.element_positions
    k_in = rx[None, :, :] - els[:, None, :]                     # [N, B, 3]
    k_in = k_in / np.linalg.norm(k_in, axis=-1, keepdims=True)
    cos_theta = np.clip(np.sum(k_in * _COSINE_NORMAL, axis=-1), 0.0, 1.0)
    expected = free_space_channel(els, rx, 0.01) * cos_theta
    assert np.allclose(h_rx, expected, rtol=1e-12)
    assert np.all(h_rx[:, 2] == 0)          # 背面 rx 的腿全被裁掉
    assert np.all(h_rx[:, :2] != 0)         # 正面 rx 的腿保留


def test_element_factor_rx_leg_not_transposed():
    # N=B 时旧代码不炸，但 [N,N]*[N,N] 把因子转置用，静默错值。
    # 抓法：rx 整体在面板背面，按正确语义（k_in = 阵元->rx）每条腿的
    # cos 都该裁零；转置后的因子取自反方向，会全部保留。
    # 单面余弦只保留 k_in 与法向同向的腿：tx 腿要 tx 在面板背面
    # （阵元<-tx 朝 +y），rx 腿要 rx 在正面；这里 rx 在背面，全裁。
    layout = dict(center=[0.0, 1.0, 0.0], normal=[0, 1, 0],
                  layout=(2, 1, 1.0))                    # N = 2
    patterned = PanelSpec(**layout, element_factor=_cosine_pattern)
    tx = np.array([[0.5, -1.0, 0.0]])                    # 面板背面（保留）
    rx = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])    # B = 2 = N，背面（裁）
    be = FreeSpaceBackend()
    h_tx = be.tx_to_elements(tx, patterned, 0.01)
    h_rx = be.elements_to_rx(rx, patterned, 0.01)
    assert h_rx.shape == (2, 2)
    assert np.all(h_rx == 0)          # 背面 rx：正确语义下全裁
    assert np.all(h_tx != 0)          # 对照：背面 tx 腿保留（不是全链路崩）


def test_bare_sphere_occluder_rejected():
    # #9: 裸 Sphere（没包成列表）以前会掉进 provider 分支报难懂的
    # AttributeError；现在提前抛 ValueError，消息带类型名和修复提示。
    tx = np.array([[0.0, 0, 0]]); panel = PanelSpec(center=[0.0, 5, 0], normal=[0, 1, 0],
                                                    layout=(1, 1, 1.0))
    rx = np.array([[0.0, 10, 0]])
    be = FreeSpaceBackend()
    with pytest.raises(ValueError, match="got Sphere"):
        be.per_element_channels(tx, rx, panel, 0.01,
                                occluders=Sphere([0.0, 2.5, 0], 0.5))


def test_generator_occluder_rejected():
    # #9: 生成器不是 Sequence，也没有 tx_mask/rx_mask，同样提前抛错
    tx = np.array([[0.0, 0, 0]]); panel = PanelSpec(center=[0.0, 5, 0], normal=[0, 1, 0],
                                                    layout=(1, 1, 1.0))
    rx = np.array([[0.0, 10, 0]])
    be = FreeSpaceBackend()
    gen = (Sphere([0.0, 2.5, 0], 0.5) for _ in range(1))
    with pytest.raises(ValueError, match="got generator"):
        be.per_element_channels(tx, rx, panel, 0.01, occluders=gen)
