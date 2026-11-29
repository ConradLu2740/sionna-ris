# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden tests: module output vs the vendored zy-lwd reference fixture.

The fixture (``zy_lwd_v1.npz``) was extracted once from the reference
project by ``tools/extract_golden.py``; CI does not need that project.

Conventions under test (from the spec):

- link matrices follow the ``signal_y_batch`` convention: AP-to-IRS legs
  unmasked, IRS-to-ROI legs masked by the vendored ``v_S_R``;
- amplitude law ``sqrt(0.1)/d`` at wavelength 0.01 m;
- the composed two-hop channel at frame 0 (all-zero phases) is the
  unmasked product ``(S_R_raw diag(Phi(t0)) A_R_raw)`` for panel 0.

Hard gate: relative error below 1e-4 (complex64 reference vs float64
module; expected error ~4e-6, worst-case envelope ~2.5e-4).
"""

from pathlib import Path

import numpy as np
import pytest

from sionna_ris.backend.free_space import FreeSpaceBackend
from sionna_ris.channel import RISChannel
from sionna_ris.panel import PanelSpec
from sionna_ris.phase import PhaseSchedule

GOLDEN = Path(__file__).parent / "zy_lwd_v1.npz"
WAVELENGTH = 0.01
AMPLITUDE = np.sqrt(0.1)
GATE = 1e-4


@pytest.fixture(scope="module")
def golden():
    with np.load(GOLDEN) as z:
        return {k: z[k] for k in z.files}


def _panel_from_elements(golden, idx):
    # 显式位置逃生口：阵元位置直接来自 vendored 数据，排除布局推导差异
    els = golden["irs_elements"]
    half = len(els) // 2
    block = els[:half] if idx == 0 else els[half:]
    return PanelSpec(center=golden["panel_centers"][idx], normal=[0, 1, 0],
                     positions=block)


def _rel(got, exp):
    return np.abs(got - exp) / (np.abs(exp) + 1e-30)


def test_a_r_matches(golden):
    be = FreeSpaceBackend()
    aps = golden["aps"]                       # [12,3]
    panel = _panel_from_elements(golden, 0)
    # signal_y_batch 口径：A_R 不乘掩码；幅度律 sqrt(0.1)/d，λ=0.01 m
    got = be.tx_to_elements(aps, panel, wavelength=WAVELENGTH,
                            amplitude=AMPLITUDE).T          # [16,12]
    exp = golden["A_R_raw"][:16]
    rel = _rel(got, exp)
    assert rel.max() < GATE
    print(f"golden A_R max rel err = {rel.max():.3e}")


def test_s_r_matches_with_vendored_mask(golden):
    be = FreeSpaceBackend()
    roi = golden["roi_centers"]               # [4096,3]
    panel = _panel_from_elements(golden, 0)
    # S_R 口径：乘 V["S_R"]（signal_y_batch 乘掩码）；面板 0 = 前 16 阵元
    got = be.elements_to_rx(roi, panel, wavelength=WAVELENGTH,
                            amplitude=AMPLITUDE).T * golden["v_S_R"][:, :16]
    exp = golden["S_R_masked"][:, :16]
    rel = _rel(got, exp)
    assert rel.max() < GATE
    print(f"golden S_R max rel err = {rel.max():.3e}")


def test_apply_composed_channel_matches(golden):
    # 单块面板的合成信道 H(t0)：模块 apply 与 vendored 期望对拍（完整四跳
    # 组合在 examples/zy_lwd_adapter.py）
    be = FreeSpaceBackend()
    aps = golden["aps"]; roi = golden["roi_centers"]
    panel = _panel_from_elements(golden, 0)
    h_tx = be.tx_to_elements(aps, panel, WAVELENGTH, amplitude=AMPLITUDE)
    h_rx = be.elements_to_rx(roi, panel, WAVELENGTH, amplitude=AMPLITUDE)
    sched = PhaseSchedule(golden["phase_schedule"][0][:16][None, :])  # 帧 0
    H = RISChannel(h_tx, h_rx, WAVELENGTH).apply(sched)              # [1,4096,12]
    exp = golden["expected_H_t0"]                                     # [4096,12]
    abserr = np.abs(H[0] - exp)
    rel = _rel(H[0], exp)
    assert rel.max() < GATE
    # 近零元素（16 项混号求和的 cancellation 点）会把相对误差放大到 ~1e-4，
    # 绝对误差才是那里的诚实尺度；观测 abs max 1.5e-08，给 1e-6 硬门。
    assert abserr.max() < 1e-6
    print(f"golden H(t0) max rel err = {rel.max():.3e}, "
          f"max abs err = {abserr.max():.3e}")


def test_apply_composed_channel_matches_nonzero_frame(golden):
    # Review Focus #4 的参照边界：帧 0 相位全零，e^{+iφ} 与 e^{-iφ} 不可
    # 区分；帧 1 是第一个非零帧，钉死相位符号（th = exp(1j*phi)，无共轭，
    # 与参考管线 data_ch4 的 signal_y_batch 一致）。
    assert golden["phase_schedule"][0].max() == 0.0
    assert golden["phase_schedule"][1].max() > 0.0
    be = FreeSpaceBackend()
    aps = golden["aps"]; roi = golden["roi_centers"]
    panel = _panel_from_elements(golden, 0)
    h_tx = be.tx_to_elements(aps, panel, WAVELENGTH, amplitude=AMPLITUDE)
    h_rx = be.elements_to_rx(roi, panel, WAVELENGTH, amplitude=AMPLITUDE)
    sched = PhaseSchedule(golden["phase_schedule"][1][:16][None, :])  # 帧 1
    H = RISChannel(h_tx, h_rx, WAVELENGTH).apply(sched)
    exp = golden["expected_H_t1"]
    abserr = np.abs(H[0] - exp)
    rel = _rel(H[0], exp)
    assert rel.max() < GATE and abserr.max() < 1e-6
    print(f"golden H(t1) max rel err = {rel.max():.3e}, "
          f"max abs err = {abserr.max():.3e}")
