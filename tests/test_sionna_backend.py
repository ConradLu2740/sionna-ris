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
from sionna_ris.occlusion import Mesh, Sphere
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
    # 形状契约（P3.1 防文档回归）：a 为 [rx_ant, tx_ant, paths]，
    # tau/doppler 为 1-D [paths]；Returns 段曾把三者都写成 [rx_ant,
    # tx_ant, paths]
    assert comp["a"].ndim == 3
    assert comp["tau"].ndim == 1
    assert comp["doppler"].ndim == 1
    assert comp["a"].shape == (1, 1, comp["tau"].shape[0])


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
    comp_module = be.non_ris_paths("tx", "rx", convention="module")
    a_module = comp_module["a"][0, 0, 0]
    # 形状契约（P3.1 防文档回归）：a 为 [rx_ant, tx_ant, paths]，
    # tau/doppler 为 1-D [paths]；两种约定形状一致
    for comp in (comp_sionna, comp_module):
        assert comp["a"].ndim == 3
        assert comp["tau"].ndim == 1
        assert comp["doppler"].ndim == 1
        assert comp["a"].shape == (1, 1, comp["tau"].shape[0])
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


def test_element_factor_rx_leg_matches_free_space():
    # 两后端在 element_factor 下 rx 腿逐位一致（且形状为 [N, B]）。
    # 无遮挡体时 sionna 后端与 numpy 后端同几何，此前 rx 腿的因子
    # 轴错位在 N!=B 时直接抛 ValueError，两后端都过不去。
    layout = dict(center=[0.0, 1.0, 0.0], normal=[0, 1, 0],
                  layout=(2, 2, 0.5))                    # N = 4
    patterned = PanelSpec(**layout,
                          element_factor=lambda k_in, k_out:
                          np.clip(np.sum(k_in * np.array([0.0, 1.0, 0.0]),
                                         axis=-1), 0.0, 1.0))
    tx = np.array([[-1.0, 0.0, 0.5]])
    rx = np.array([[0.5, 3.0, 0.5], [-0.5, 3.0, -0.5]])  # B = 2 != N
    fs = FreeSpaceBackend().per_element_channels(tx, rx, patterned, 0.01)
    sr = SionnaRTBackend().per_element_channels(tx, rx, patterned, 0.01)
    assert fs.h_rx.shape == (4, 2) and sr.h_rx.shape == (4, 2)
    assert np.allclose(fs.h_rx, sr.h_rx, atol=1e-12)
    assert np.allclose(fs.h_tx, sr.h_tx, atol=1e-12)


def test_provider_cache_key_includes_variant():
    # #5：provider 的场景绑定在建造时的 mi.variant() 上，缓存键必须
    # 含当前变体名，否则 mi.set_variant() 之后会命中旧变体建的场景。
    # 这里只单测键的构造，不真切变体：mi.set_variant 是进程全局状态，
    # 在本文件内切换会污染同进程其他测试（它们建在同一变体上）。
    from sionna_ris.backend.sionna_rt import _provider_key

    spheres = [Sphere([0.0, 2.5, 0], 0.5)]
    geometry = tuple((tuple(np.round(s.center, 12)), s.radius)
                     for s in spheres)
    key_a = _provider_key(spheres, "scalar_rgb")
    key_b = _provider_key(spheres, "cuda_ad_mono_polarized")
    # 不同变体 -> 不同键；同变体同几何 -> 相等键；几何部分保持原格式
    assert key_a != key_b
    assert key_a == _provider_key(spheres, "scalar_rgb")
    assert key_a[0] == "scalar_rgb"
    assert key_a[1] == geometry
    # 空遮挡体集的键同样带变体名
    assert _provider_key([], "scalar_rgb") != _provider_key([],
                                                           "llvm_ad_mono")
    # 键可哈希（dict/OrderedDict 的键必须可哈希）
    assert len({key_a, key_b, key_a}) == 2


def test_provider_cache_key_tracks_active_variant():
    # #5 的集成侧：_sphere_mask 实际使用的缓存键必须包含当前变体名。
    # 不调 mi.set_variant（进程全局状态，会污染同进程其他测试），
    # 改为验证 mi.variant() 出现在缓存键里。
    be = SionnaRTBackend()
    spheres = [Sphere([0.0, 2.5, 0], 0.5)]
    pts = np.array([[0.0, 0.0, 0.0]])
    mask = be._sphere_mask(pts, np.array([[0.0, 5.0, 0.0]]), spheres)
    assert mask.shape == (1, 1)
    assert len(be._provider_cache) == 1
    (key,) = be._provider_cache
    assert key[0] == mi.variant()
    assert key[1] == tuple((tuple(np.round(s.center, 12)), s.radius)
                           for s in spheres)


def test_provider_cache_bounded_fifo():
    # #6：每个遮挡体集一个 mitsuba 场景，动画遮挡体（每帧新球集）会
    # 让无界 dict 无限泄漏。缓存上限 32 + FIFO 淘汰最早插入项。
    from sionna_ris.backend.sionna_rt import (_PROVIDER_CACHE_LIMIT,
                                              _provider_key)

    be = SionnaRTBackend()
    from_pts = np.array([[0.0, 0.0, 0.0]])
    to_pts = np.array([[0.0, 5.0, 0.0]])
    sets = [[Sphere([float(i), 2.5, 0], 0.5)] for i in range(33)]
    keys = [_provider_key(s, mi.variant()) for s in sets]

    be._sphere_mask(from_pts, to_pts, sets[0])
    first_provider = be._provider_cache[keys[0]]
    for spheres in sets[1:]:
        be._sphere_mask(from_pts, to_pts, spheres)

    # 上限 32，且淘汰的是最早插入的那个键
    assert len(be._provider_cache) == _PROVIDER_CACHE_LIMIT
    assert keys[0] not in be._provider_cache
    assert keys[-1] in be._provider_cache          # 最新插入的仍在
    # 被淘汰的键再次访问会重建（provider 对象焕然一新）而不是报错
    mask = be._sphere_mask(from_pts, to_pts, sets[0])
    assert mask.shape == (1, 1)
    assert be._provider_cache[keys[0]] is not first_provider
    assert len(be._provider_cache) == _PROVIDER_CACHE_LIMIT
    # 掩码语义在重建后仍然正确（球心在 (0,2.5,0)，腿沿 y 轴 -> 被挡）
    assert mask[0, 0] == 0


def _wall_mesh(center, half):
    """Inline mitsuba shape dict for a thin cubic wall (no fixture file)."""
    return Mesh({
        "type": "cube",
        "to_world": mi.ScalarTransform4f.translate(center).scale(half),
    })


def test_ray_test_mesh_wall_blocks_crossing_leg():
    # 内联 mitsuba dict 定义的薄墙（中心 y=5，x/z 向半宽 2、y 向半厚 0.1）：
    # dict source 直接作 scene 子条目（自带 "type" 键，不与 scene 的
    # "type": "scene" 冲突），穿墙腿掩码 0、绕开腿掩码 1
    from sionna_ris.backend.sionna_rt import RayTestProvider

    provider = RayTestProvider([_wall_mesh([0.0, 5.0, 0.0],
                                           [2.0, 0.1, 2.0])])
    a = np.array([[0.0, 0, 0], [5.0, 0, 0]])
    b = np.array([[0.0, 10, 0], [5.0, 10, 0]])
    mask = provider(a, b, None)
    assert mask.shape == (2, 2)
    assert mask[0, 0] == 0    # (0,0,0)->(0,10,0) 穿过 (0,5,0)，墙内
    assert mask[0, 1] == 1    # 该腿在 y=5 处 x=2.5，墙外（半宽 2）
    assert mask[1, 0] == 1    # 对称，同样绕开
    assert mask[1, 1] == 1    # x=5 全程在墙外


def test_ray_test_mesh_wall_end_to_end():
    # 端到端：tx 腿穿墙被置零，rx 腿（阵元与 rx 同在墙上方）不受影响
    tx = np.array([[0.0, 0, 0]]); rx = np.array([[0.0, 10, 0]])
    panel = PanelSpec(center=[0.0, 7.5, 0], normal=[0, 1, 0],
                      layout=(1, 1, 1.0))
    be = SionnaRTBackend()
    wall = _wall_mesh([0.0, 5.0, 0.0], [2.0, 0.1, 2.0])
    free = be.per_element_channels(tx, rx, panel, 0.01)
    blocked = be.per_element_channels(tx, rx, panel, 0.01,
                                      occluders=[wall])
    assert abs(free.h_tx[0, 0]) > 0 and blocked.h_tx[0, 0] == 0
    assert blocked.h_rx[0, 0] != 0
    # mesh 键可哈希：provider 缓存实收一条且被复用
    assert len(be._provider_cache) == 1


def test_ray_test_mixed_sphere_and_mesh():
    # 球+mesh 混合列表：球挡 tx 腿、墙挡 rx 腿，两种遮挡都生效
    tx = np.array([[0.0, 0, 0]]); rx = np.array([[0.0, 10, 0]])
    panel = PanelSpec(center=[0.0, 2.5, 0], normal=[0, 1, 0],
                      layout=(1, 1, 1.0))
    sphere = Sphere([0.0, 1.25, 0], 0.5)               # 球心在 tx 腿上
    wall = _wall_mesh([0.0, 6.0, 0.0], [2.0, 0.1, 2.0])  # 墙横跨 rx 腿
    be = SionnaRTBackend()
    free = be.per_element_channels(tx, rx, panel, 0.01)
    only_sphere = be.per_element_channels(tx, rx, panel, 0.01,
                                          occluders=[sphere])
    only_wall = be.per_element_channels(tx, rx, panel, 0.01,
                                        occluders=[wall])
    both = be.per_element_channels(tx, rx, panel, 0.01,
                                   occluders=[sphere, wall])
    assert abs(free.h_tx[0, 0]) > 0 and abs(free.h_rx[0, 0]) > 0
    assert only_sphere.h_tx[0, 0] == 0 and only_sphere.h_rx[0, 0] != 0
    assert only_wall.h_tx[0, 0] != 0 and only_wall.h_rx[0, 0] == 0
    assert both.h_tx[0, 0] == 0 and both.h_rx[0, 0] == 0


def test_provider_key_supports_mixed_mesh_list():
    # _provider_key 泛化：球部分保持既有几何格式，mesh 部分可哈希可复现
    from pathlib import Path

    from sionna_ris.backend.sionna_rt import _provider_key

    wall = _wall_mesh([0.0, 5.0, 0.0], [2.0, 0.1, 2.0])
    sphere = Sphere([0.0, 2.5, 0], 0.5)
    key = _provider_key([sphere, wall], "scalar_rgb")
    assert key[0] == "scalar_rgb"
    assert key[1][0] == (tuple(np.round(sphere.center, 12)), sphere.radius)
    assert key == _provider_key([sphere, wall], "scalar_rgb")
    assert len({key, _provider_key([sphere, wall], "llvm_ad_mono")}) == 2
    # 文件路径 source：键取 str 形式（str 与 Path 等价）
    file_mesh = Mesh(Path(__file__))
    key_file = _provider_key([file_mesh], "scalar_rgb")
    assert key_file[1] == (("path", str(Path(__file__))),)
    assert key_file == _provider_key([Mesh(str(Path(__file__)))],
                                     "scalar_rgb")
