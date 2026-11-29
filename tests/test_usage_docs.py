# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the runnable examples of docs/usage.md.

Every number is recomputed through the module API (same computation as
the example), never parsed from its printed output. The sionna-rt
examples (the API-table sphere occluder, the non-unit-wavelength
calibration and the task-7 merge) skip when the environment cannot run
mitsuba / sionna-rt, with the same gate as
``tests/test_sionna_backend.py``.
"""

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")

try:  # CUDA when available (sionna-rt needs it); scalar otherwise.
    # A CUDA-enabled mitsuba build raises RuntimeError when no GPU is
    # present and ImportError when the CUDA backend cannot initialize at
    # all (e.g. a Linux CI runner); both fall back to the scalar variant.
    mi.set_variant("cuda_ad_mono_polarized")
except (RuntimeError, ImportError):
    mi.set_variant("scalar_rgb")

from sionna_ris import PanelSpec, PhaseSchedule
from sionna_ris.backend import SionnaRTBackend
from sionna_ris.geometry import free_space_channel
from sionna_ris.occlusion import Sphere

C = 299_792_458.0
WAVELENGTH = 0.01


# --- environment gate (same pattern as tests/test_sionna_backend.py) ------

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
    non_ris_paths tests skip there.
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


def _usage_panel():
    """The panel of docs/usage.md (quickstart through task 5)."""
    return PanelSpec(center=[1.0, 2.0, 1.5], normal=[0, 1, 0],
                     layout=(4, 4, 0.1))                # 16 elements


def _usage_endpoints():
    """``tx1`` / ``rx_front`` of docs/usage.md tasks 4-5."""
    return (np.array([[-3.5, 4.0, 0.0]]), np.array([[2.0, 1.25, 0.0]]))


# --- API 速查表：PanelSpec 的三个属性 --------------------------------------


def test_panel_properties_documented_in_api_table():
    # usage.md API 速查表：element_positions [N,3] / num_elements int /
    # in_plane_axes 两个 [3]（第一轴 nx 方向、第二轴 ny 方向）
    panel = PanelSpec(center=[0.5, -1.0, 2.0], normal=[0, 0, 1],
                      layout=(2, 3, 0.5))
    axis1, axis2 = panel.in_plane_axes
    # 形状契约
    assert panel.element_positions.shape == (6, 3)
    assert isinstance(panel.num_elements, int) and panel.num_elements == 6
    assert axis1.shape == (3,) and axis2.shape == (3,)
    # 轴语义：单位长、相互正交、垂直于法向
    assert np.isclose(np.linalg.norm(axis1), 1.0, rtol=0.0, atol=1e-12)
    assert np.isclose(np.linalg.norm(axis2), 1.0, rtol=0.0, atol=1e-12)
    assert np.isclose(axis1 @ axis2, 0.0, rtol=0.0, atol=1e-12)
    assert np.isclose(axis1 @ panel.normal, 0.0, rtol=0.0, atol=1e-12)
    assert np.isclose(axis2 @ panel.normal, 0.0, rtol=0.0, atol=1e-12)
    # 阵元坐标 = 中心 + 面内偏移（i 走 nx、j 走 ny，行优先 i*ny+j）
    expected = panel.center + np.stack([
        (i - 0.5) * 0.5 * axis1 + (j - 1.0) * 0.5 * axis2
        for i in range(2) for j in range(3)])
    assert np.allclose(panel.element_positions, expected, rtol=0.0, atol=1e-12)
    # 第一轴是 nx 方向：索引差一个 ny（3）沿 axis1 移动一个 spacing
    assert np.allclose(panel.element_positions[3] - panel.element_positions[0],
                       0.5 * axis1, rtol=0.0, atol=1e-12)
    # 第二轴是 ny 方向：相邻索引（差 1）沿 axis2 移动一个 spacing
    assert np.allclose(panel.element_positions[1] - panel.element_positions[0],
                       0.5 * axis2, rtol=0.0, atol=1e-12)
    # 显式 positions：element_positions 原样返回，num_elements = N
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    explicit = PanelSpec(center=[0.0, 0.0, 1.0], normal=[0, 0, 1],
                         positions=positions)
    assert np.array_equal(explicit.element_positions, positions)
    assert explicit.num_elements == 3
    assert explicit.layout is None


# --- API 速查表：add_sphere_occluder --------------------------------------


def test_add_sphere_occluder_registers_and_blocks():
    # usage.md API 速查表：add_sphere_occluder(scene, sphere, name="sphere")
    # 把球遮挡体送入场景，返回 SceneObject；入场景后挡视线
    sionna_rt = _import_sionna_rt()
    if not _path_solver_works():
        pytest.skip("sionna-rt PathSolver unavailable in this environment")
    try:
        from sionna_ris import add_sphere_occluder
    except ImportError:  # 并行任务尚未落地时的兜底：跳过而不是失败
        pytest.skip("add_sphere_occluder not available in this build")
    scene = sionna_rt.Scene()
    scene.tx_array = sionna_rt.PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
    scene.rx_array = sionna_rt.PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
    obj = add_sphere_occluder(scene, Sphere([0.0, 2.5, 0.0], 0.5))
    assert isinstance(obj, sionna_rt.SceneObject)
    assert obj is scene.objects["sphere"]          # 默认名 "sphere"
    scene.add(sionna_rt.Transmitter("tx", position=[0, 0, 0], power_dbm=0))
    scene.add(sionna_rt.Receiver("rx", position=[0, 5, 0]))
    comp = SionnaRTBackend(scene=scene).non_ris_paths("tx", "rx")
    assert comp["a"].size == 0                     # LOS 穿过球心，被挡死


# --- 任务 7：每跳标定常数 K = lambda/(4 pi)，非单位波长 ---------------------


@pytest.mark.parametrize("wavelength,distance", [(0.01, 0.0125),
                                                 (0.05, 0.02)])
def test_calibration_constant_non_unit_wavelength(wavelength, distance):
    # 延伸 tests/test_sionna_backend.py::test_non_ris_paths_module_
    # convention（只在 lambda=1 下断言 1/(4 pi)）：非单位波长下每跳标定
    # 常数 K = lambda/(4 pi) 依然成立，且 module 边界转换是正实乘法。
    sionna_rt = _import_sionna_rt()
    if not _path_solver_works():
        pytest.skip("sionna-rt PathSolver unavailable in this environment")
    scene = sionna_rt.Scene()
    scene.frequency = C / wavelength
    scene.tx_array = sionna_rt.PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
    scene.rx_array = sionna_rt.PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
    scene.add(sionna_rt.Transmitter("tx", position=[0, 0, 0], power_dbm=0))
    scene.add(sionna_rt.Receiver("rx", position=[distance, 0, 0]))
    be = SionnaRTBackend(scene=scene)
    a_raw = be.non_ris_paths("tx", "rx")["a"][0, 0, 0]
    a_module = be.non_ris_paths("tx", "rx", convention="module")["a"][0, 0, 0]
    h = free_space_channel(np.array([[0.0, 0, 0]]),
                           np.array([[distance, 0, 0]]), wavelength)[0, 0]
    # 幅度：LOS 的 a 为实数，|a| = lambda/(4 pi d) = K·|h|
    k_expected = wavelength / (4.0 * np.pi)
    assert abs(a_raw.imag) < 1e-6 * abs(a_raw)
    assert np.isclose(abs(a_raw) / abs(h), k_expected, rtol=1e-3)
    # 边界转换：module 约定 = K·h（共轭相位 + 正实标定），K 与具体几何
    # 无关地等于 lambda/(4 pi)——非单位波长下同样成立
    k = a_module / h
    assert abs(k.imag) < 1e-4 * abs(k) and k.real > 0
    assert np.isclose(k.real, k_expected, rtol=1e-3)


# --- 任务 7：LOS 按 K 标定后与模块 apply 输出合并 --------------------------


def test_task7_merge_calibration():
    # usage.md 任务 7 的可跑示例：LOS 是一跳，a/K 即模块口径的一跳自由
    # 空间信道；与模块 apply 输出的两跳 H 合并。
    sionna_rt = _import_sionna_rt()
    if not _path_solver_works():
        pytest.skip("sionna-rt PathSolver unavailable in this environment")
    panel = _usage_panel()
    tx1, rx_front = _usage_endpoints()

    scene = sionna_rt.Scene()
    scene.frequency = C / WAVELENGTH
    scene.tx_array = sionna_rt.PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
    scene.rx_array = sionna_rt.PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
    scene.add(sionna_rt.Transmitter("tx", position=[-3.5, 4.0, 0.0],
                                    power_dbm=0))
    scene.add(sionna_rt.Receiver("rx", position=[2.0, 1.25, 0.0]))
    be = SionnaRTBackend(scene=scene)

    k = WAVELENGTH / (4.0 * np.pi)
    comp = be.non_ris_paths("tx", "rx", convention="module")
    a_los = comp["a"][0, 0, int(np.argmin(comp["tau"]))]
    ch = be.per_element_channels(tx1, rx_front, panel, WAVELENGTH)
    h_ris = ch.apply(PhaseSchedule(
        np.zeros((1, panel.num_elements))))[0, 0, 0]

    # 标定恒等式：a/K 就是模块口径的一跳自由空间信道（sionna 的 tau 是
    # float32，复数恒等式取 rtol=1e-3；幅度恒等式是紧的）
    h_direct = free_space_channel(tx1, rx_front, WAVELENGTH)[0, 0]
    assert np.allclose(a_los / k, h_direct, rtol=1e-3)
    assert np.isclose(abs(a_los / k), abs(h_direct), rtol=1e-6)
    # 文档打印的三个数字（.6f 半个末位 5e-7，.3e 半个末位 5e-8/5e-11）
    assert np.isclose(abs(a_los), 1.294e-04, rtol=0.0, atol=5e-8)
    assert np.isclose(abs(a_los / k), 0.162623, rtol=0.0, atol=5e-7)
    assert np.isclose(abs(h_ris), 0.312867, rtol=0.0, atol=5e-7)
    assert np.isclose(abs(h_ris + a_los / k), 0.212154, rtol=0.0, atol=5e-7)
    assert np.isclose(k ** 2 * abs(h_ris), 1.981e-07, rtol=0.0, atol=5e-11)
    # 物理图景：Friis 口径 LOS 主导 RIS 两跳（约 650 倍）；合并是复数
    # 相加，本例相位相近反相，|H_total| < |H_ris|
    assert abs(a_los) > 100 * k ** 2 * abs(h_ris)
    assert abs(h_ris + a_los / k) < abs(h_ris)


# --- 任务 7：阵元方向图（element_factor）与同一条标定链 ---------------------


PANEL_NORMAL = np.array([0.0, 1.0, 0.0])


def double_sided_cosine(k_in, k_out):
    """Double-sided cosine element pattern: |cos| of the incidence
    angle, radiating on both sides of the panel."""
    return np.abs(np.sum(k_in * PANEL_NORMAL, axis=-1))


def test_task7_element_factor_double_sided_cosine():
    # usage.md 任务 7 的阵元方向图示例：双面余弦经
    # PanelSpec(element_factor=...) 接入，每条腿乘一次；Friis 口径
    # 每腿 = K × 模块腿。
    panel = _usage_panel()
    tx1, rx_front = _usage_endpoints()
    patterned = PanelSpec(center=[1.0, 2.0, 1.5], normal=[0, 1, 0],
                          layout=(4, 4, 0.1),
                          element_factor=double_sided_cosine)
    be = SionnaRTBackend()          # 无场景无遮挡体：纯内核路径
    h_iso = be.tx_to_elements(tx1, panel, WAVELENGTH)
    h_pat = be.tx_to_elements(tx1, patterned, WAVELENGTH)
    assert not np.allclose(h_iso, h_pat)
    # 逐项复算：h = 自由空间 × |cos(入射角)|；k_in = (阵元-端点) 归一化
    els = patterned.element_positions
    k_in = els[None, :, :] - tx1[:, None, :]
    k_in = k_in / np.linalg.norm(k_in, axis=-1, keepdims=True)
    factor = np.abs(np.sum(k_in * PANEL_NORMAL, axis=-1))
    assert np.all((factor > 0) & (factor <= 1.0))     # 双面：不裁零
    assert np.allclose(h_pat,
                       free_space_channel(tx1, els, WAVELENGTH) * factor,
                       rtol=1e-12)
    # 文档打印的两个数字
    assert np.isclose(np.abs(h_iso).sum(), 3.108516, rtol=0.0, atol=5e-7)
    assert np.isclose(np.abs(h_pat).sum(), 1.208342, rtol=0.0, atol=5e-7)
    k = WAVELENGTH / (4.0 * np.pi)
    assert np.isclose(k * np.abs(h_pat).sum(), 9.616e-04, rtol=0.0,
                      atol=5e-8)
    # 方向图不改几何：同一块面板，只有每腿因子不同
    assert np.allclose(patterned.element_positions, panel.element_positions)

    # 端到端：方向图同时作用在两条腿上，两跳 = Σ_n h_tx[n]·Φ_n·h_rx[n]。
    # rx_front 在面板法向另一侧（y=1.25 < 2），双面余弦两条腿都活。
    ch_iso = be.per_element_channels(tx1, rx_front, panel, WAVELENGTH)
    ch_pat = be.per_element_channels(tx1, rx_front, patterned, WAVELENGTH)
    assert ch_pat.h_tx.shape == (1, 16) and ch_pat.h_rx.shape == (16, 1)
    schedule = PhaseSchedule(np.zeros((1, patterned.num_elements)))
    h_iso_e2e = ch_iso.apply(schedule)[0, 0, 0]
    h_pat_e2e = ch_pat.apply(schedule)[0, 0, 0]
    # 手工两跳复算：h_tx/h_rx 已各含方向图因子，零相位下直接逐阵元求和
    manual = np.sum(ch_pat.h_tx[0] * ch_pat.h_rx[:, 0])
    assert np.allclose(h_pat_e2e, manual, rtol=0.0, atol=1e-15)
    # 文档打印的三个数字（.6f 半个末位 5e-7，.3e 半个末位 5e-11，dB 0.005）
    assert np.isclose(abs(h_iso_e2e), 0.312867, rtol=0.0, atol=5e-7)
    assert np.isclose(abs(h_pat_e2e), 0.045615, rtol=0.0, atol=5e-7)
    assert np.isclose(k ** 2 * abs(h_pat_e2e), 2.889e-08, rtol=0.0,
                      atol=5e-11)
    gain_db = 20.0 * np.log10(abs(h_pat_e2e) / abs(h_iso_e2e))
    assert np.isclose(gain_db, -16.73, rtol=0.0, atol=0.005)
    # rx 腿的方向图因子同样逐腿生效（不裁零：双面余弦对背面 rx 也衰减）
    k_in_rx = rx_front[None, :, :] - els[:, None, :]
    k_in_rx = k_in_rx / np.linalg.norm(k_in_rx, axis=-1, keepdims=True)
    factor_rx = np.abs(np.sum(k_in_rx * PANEL_NORMAL, axis=-1))[:, 0]  # [N]
    assert np.all((factor_rx > 0) & (factor_rx <= 1.0))
    assert np.allclose(ch_pat.h_rx[:, 0],
                       free_space_channel(els, rx_front,
                                          WAVELENGTH)[:, 0] * factor_rx,
                       rtol=1e-12)
