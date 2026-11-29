# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for occlusion: sphere mask criterion and external mask provider."""

from pathlib import Path

import numpy as np
import pytest

from sionna_ris.occlusion import (ExternalMaskProvider, Mesh, Sphere,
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


def test_plane_wall_provider_masks_crossing_legs():
    # docs/extending.md 第 2 节的平面墙 provider：y=y0 的墙，
    # 跨墙腿掩码 0、同侧 1（墙面自身归上半空间）
    from sionna_ris.backend.free_space import FreeSpaceBackend
    from sionna_ris.panel import PanelSpec

    def make_wall_provider(y0):
        """Occlusion provider for an infinite wall in the plane y = y0.

        A leg is blocked when its endpoints fall in opposite open
        half-spaces (one strictly below y0, one at or above it); the wall
        itself belongs to the upper half-space. The wall position is
        closed over, so the occluders argument is unused.
        """

        def wall_provider(from_pts, to_pts, occluders):
            from_pts = np.asarray(from_pts, dtype=np.float64)
            to_pts = np.asarray(to_pts, dtype=np.float64)
            below_from = from_pts[:, 1] < y0                 # [A]
            below_to = to_pts[:, 1] < y0                     # [B]
            crossed = below_from[:, None] != below_to[None, :]   # [A,B]
            return (~crossed).astype(np.float64)

        return wall_provider

    y0 = 1.0
    provider = make_wall_provider(y0)
    # 三点：墙下 / 墙上 / 贴墙（贴墙归上半空间）
    pts = np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 1.0, 0.0]])
    m = provider(pts, pts, None)
    assert m.shape == (3, 3)
    expected = np.array([[1.0, 0.0, 0.0],   # 下 vs 下/上/贴墙
                         [0.0, 1.0, 1.0],   # 上 vs 下/上/贴墙
                         [0.0, 1.0, 1.0]])  # 贴墙 vs 下/上/贴墙
    assert np.array_equal(m, expected)

    # 经 ExternalMaskProvider 接入 FreeSpaceBackend（文档给的接法）：
    # tx 腿跨墙被置零，rx 腿（阵元与端点都在墙上方）保持开放
    tx = np.array([[0.0, 0.0, 0.0]])
    panel = PanelSpec(center=[0.0, 5.0, 0.0], normal=[0, 1, 0],
                      layout=(1, 1, 1.0))
    rx = np.array([[0.0, 10.0, 0.0]])
    masks = ExternalMaskProvider({
        "tx": provider(tx, panel.element_positions, None),      # [1, N]
        "rx": provider(panel.element_positions, rx, None),      # [N, 1]
    })
    assert masks.tx_mask.shape == (1, 1) and masks.tx_mask[0, 0] == 0
    assert masks.rx_mask.shape == (1, 1) and masks.rx_mask[0, 0] == 1
    be = FreeSpaceBackend()
    free = be.per_element_channels(tx, rx, panel, 0.01)
    blocked = be.per_element_channels(tx, rx, panel, 0.01,
                                      occluders=masks)
    assert free.h_tx[0, 0] != 0 and blocked.h_tx[0, 0] == 0
    assert blocked.h_rx[0, 0] != 0


def test_mesh_construction_accepts_path_and_dict():
    # dict source：mitsuba shape dict，必须含 "type" 键；构造不碰 mitsuba
    mesh = Mesh({"type": "cube"})
    assert mesh.source == {"type": "cube"}
    # 路径 source：str 与 Path 等价（本测试文件自身即存在的文件）
    here = Path(__file__)
    assert Mesh(here).source == here
    assert Mesh(str(here)).source == str(here)


def test_mesh_construction_rejects_bad_sources():
    with pytest.raises(ValueError, match="does not exist"):
        Mesh("no_such_mesh_file.obj")        # 路径不存在
    with pytest.raises(ValueError, match="type"):
        Mesh({"to_world": 1.0})              # dict 缺 "type" 键
    with pytest.raises(ValueError, match="int"):
        Mesh(42)                             # 非法 source 类型
    with pytest.raises(ValueError, match="NoneType"):
        Mesh(None)
    with pytest.raises(ValueError, match="list"):
        Mesh([1, 2, 3])                      # 既不是路径也不是 dict


def test_mask_from_spheres_rejects_mesh():
    # D9 能力不对称：mesh 遮挡需要光线追踪，自由空间判据必须抛清晰错误
    a = np.array([[-1.0, 0, 0]]); b = np.array([[1.0, 0, 0]])
    with pytest.raises(ValueError, match="SionnaRTBackend"):
        mask_from_spheres(a, b, [Mesh({"type": "cube"})])
    # 混合列表同样抛错（不静默只算球）
    with pytest.raises(ValueError, match="ExternalMaskProvider"):
        mask_from_spheres(a, b, [Sphere([0, 0, 0], 0.05),
                                 Mesh({"type": "cube"})])
