# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for examples/phase_optimization.py.

Every number is recomputed through the module API (same computation as
the example), never parsed from its printed output. This file also
carries the coverage for the runnable examples of docs/extending.md:
the custom backend protocol, the element-factor pattern, and the
continuous-time phase source (the wall provider lives in
tests/test_occlusion.py).
"""

import numpy as np

from sionna_ris import PanelSpec, PhaseSchedule
from sionna_ris.backend import FreeSpaceBackend
from sionna_ris.backend.base import Backend
from sionna_ris.channel import RISChannel
from sionna_ris.geometry import free_space_channel

WAVELENGTH = 0.01


def _example_channel():
    """The (TX, RX, panel) setup of examples/phase_optimization.py."""
    panel = PanelSpec(center=[1.0, 2.0, 1.5], normal=[0, 1, 0],
                      layout=(4, 4, 0.1))            # 16 elements
    tx = np.array([[-3.5, 4.0, 0.0]])                # 1 AP antenna
    rx = np.array([[2.0, 1.25, 0.0]])                # 1 target point
    channel = FreeSpaceBackend().per_element_channels(
        tx, rx, panel, WAVELENGTH)
    return panel, tx, rx, channel


def _gain(channel, phases):
    """|H| of the single (TX, RX) pair under one phase configuration."""
    return abs(channel.apply(PhaseSchedule(phases[None, :]))[0, 0, 0])


def test_zero_phase_reference_matches_manual_sum():
    panel, _, _, channel = _example_channel()
    zero = _gain(channel, np.zeros(panel.num_elements))
    manual = abs((channel.h_tx[0] * channel.h_rx[:, 0]).sum())
    assert np.isclose(zero, manual, rtol=1e-12)          # Φ=I 即逐项求和
    # 示例打印保留 6 位小数，容差取半个末位（5e-7）
    assert np.isclose(zero, 0.312867, rtol=0.0, atol=5e-7)


def test_conjugate_matching_gain():
    panel, _, _, channel = _example_channel()
    n = panel.num_elements
    conj_phase = -np.angle(channel.h_tx[0] * channel.h_rx[:, 0])
    conj = _gain(channel, conj_phase)
    zero = _gain(channel, np.zeros(n))
    assert np.isclose(20 * np.log10(conj / zero), 14.14, atol=0.05)
    # 精确恒等式：共轭相位对齐每条腿，|H| = Σ|h_tx·h_rx|（无近似）
    legs = np.abs(channel.h_tx[0] * channel.h_rx[:, 0])
    assert np.isclose(conj, legs.sum(), rtol=1e-12)


def test_conjugate_over_single_element():
    panel, _, _, channel = _example_channel()
    n = panel.num_elements
    conj_phase = -np.angle(channel.h_tx[0] * channel.h_rx[:, 0])
    conj = _gain(channel, conj_phase)
    single = abs(channel.h_tx[0, 0] * channel.h_rx[0, 0])
    assert panel.num_elements == 16
    assert np.isclose(conj / single, 16.98, atol=0.05)   # 近场下 ≈ N=16
    assert np.isclose(conj / single, n, rtol=0.10)


def test_two_bit_quantization_cost():
    panel, _, _, channel = _example_channel()
    conj_phase = -np.angle(channel.h_tx[0] * channel.h_rx[:, 0])
    conj = _gain(channel, conj_phase)
    bits = 2
    levels = 2 ** bits
    quantized = np.round(conj_phase / (2 * np.pi) * levels) \
        * (2 * np.pi) / levels
    q_conj = _gain(channel, quantized)
    assert np.isclose(20 * np.log10(conj / q_conj), 0.79, atol=0.05)
    # 量化相位确实落在 2-bit 网格上，且不优于连续共轭
    grid = quantized / (2 * np.pi) * levels
    assert np.allclose(np.mod(grid, 1.0), 0.0, atol=1e-9)
    assert q_conj < conj


def test_random_phase_gain():
    # 种子固定的均匀相位，回归示例的 random 一行
    panel, _, _, channel = _example_channel()
    n = panel.num_elements
    rng = np.random.default_rng(7)
    random = _gain(channel, rng.uniform(-np.pi, np.pi, size=n))
    zero = _gain(channel, np.zeros(n))
    assert np.isclose(20 * np.log10(random / zero), 6.44, atol=0.05)


def test_off_target_beam_collapse():
    # 共轭波束指向原目标；换一个目标点，同一相位表塌下来
    panel, tx, _, channel = _example_channel()
    conj_phase = -np.angle(channel.h_tx[0] * channel.h_rx[:, 0])
    rx_other = np.array([[2.0, -0.25, 0.0]])
    channel_other = FreeSpaceBackend().per_element_channels(
        tx, rx_other, panel, WAVELENGTH)
    conj_other = _gain(channel_other, conj_phase)
    zero_other = _gain(channel_other, np.zeros(panel.num_elements))
    assert np.isclose(20 * np.log10(conj_other / zero_other), -5.43,
                      atol=0.05)


# --- docs/extending.md 第 1 节的可跑示例：自定义 Backend ----------------


class InverseSquareBackend:
    """Minimal custom backend: module kernel, 1/d^2 amplitude law."""

    def tx_to_elements(self, tx_points, panel, wavelength,
                       amplitude=1.0, exponent=1.0, occluders=None):
        return free_space_channel(tx_points, panel.element_positions,
                                  wavelength, amplitude=amplitude,
                                  exponent=2.0)          # the only change

    def elements_to_rx(self, rx_points, panel, wavelength,
                       amplitude=1.0, exponent=1.0, occluders=None):
        return free_space_channel(panel.element_positions, rx_points,
                                  wavelength, amplitude=amplitude,
                                  exponent=2.0)

    def per_element_channels(self, tx_points, rx_points, panel, wavelength,
                             amplitude=1.0, exponent=1.0, occluders=None):
        return RISChannel(self.tx_to_elements(tx_points, panel, wavelength),
                          self.elements_to_rx(rx_points, panel, wavelength),
                          wavelength,
                          tx_points=np.asarray(tx_points, dtype=np.float64),
                          element_points=panel.element_positions,
                          rx_points=np.asarray(rx_points, dtype=np.float64))


def test_custom_backend_protocol():
    tx = np.array([[0.0, 0.0, 0.0]])
    panel = PanelSpec(center=[0.0, 3.0, 0.0], normal=[0, 1, 0],
                      layout=(1, 1, 1.0))
    rx = np.array([[0.0, 6.0, 0.0]])
    be = InverseSquareBackend()
    assert isinstance(be, Backend)               # Protocol 鸭子类型生效
    h_tx = be.tx_to_elements(tx, panel, WAVELENGTH)
    d = float(np.linalg.norm(panel.element_positions[0] - tx[0]))
    assert np.isclose(abs(h_tx[0, 0]), 1.0 / d ** 2, rtol=1e-12)  # 1/d^2
    # 端到端：单阵元零相位，apply 即 h_tx·h_rx
    channel = be.per_element_channels(tx, rx, panel, WAVELENGTH)
    H = channel.apply(PhaseSchedule(np.zeros((1, 1))))[0, 0, 0]
    assert np.isclose(H, channel.h_tx[0, 0] * channel.h_rx[0, 0],
                      rtol=1e-12)


# --- docs/extending.md 第 3 节的可跑示例：element_factor ----------------


PANEL_NORMAL = np.array([0.0, 1.0, 0.0])


def cosine_pattern(k_in, k_out):
    """Cosine element pattern: gain = cos of the incidence angle,
    clipped at zero for incidence from behind the panel."""
    cos_theta = np.clip(np.sum(k_in * PANEL_NORMAL, axis=-1), 0.0, 1.0)
    return cos_theta


def test_element_factor_cosine_pattern():
    tx = np.array([[-1.0, 0.0, 0.5]])
    layout = dict(center=[0.0, 1.0, 0.0], normal=[0, 1, 0],
                  layout=(2, 2, 0.5))
    iso = PanelSpec(**layout)
    patterned = PanelSpec(**layout, element_factor=cosine_pattern)
    be = FreeSpaceBackend()
    h_iso = be.tx_to_elements(tx, iso, WAVELENGTH)
    h_pat = be.tx_to_elements(tx, patterned, WAVELENGTH)
    assert not np.allclose(h_iso, h_pat)
    # 逐项复算：h = 自由空间 × cos(入射角)；k_in = (阵元-端点) 归一化
    els = patterned.element_positions
    k_in = els[None, :, :] - tx[:, None, :]
    k_in = k_in / np.linalg.norm(k_in, axis=-1, keepdims=True)
    cos_theta = np.clip(np.sum(k_in * PANEL_NORMAL, axis=-1), 0.0, 1.0)
    expected = free_space_channel(tx, els, WAVELENGTH) * cos_theta
    assert np.allclose(h_pat, expected, rtol=1e-12)
    assert np.all((cos_theta > 0) & (cos_theta <= 1.0))   # 正面入射不裁剪


# --- docs/extending.md 第 4 节的可跑示例：连续时间相位源 ----------------


class RampSchedule:
    """Continuous-time phase source: element n sweeps 2*pi*n*t/period.

    Implements the PhaseSchedule interface (as_complex, __len__,
    __getitem__, num_elements); RISChannel.apply consumes it unchanged.
    """

    def __init__(self, num_elements, period, num_steps):
        self._elements = int(num_elements)
        self._period = float(period)
        self._times = np.linspace(0.0, period, num_steps, endpoint=False)

    def as_complex(self):
        n = np.arange(self._elements)
        return np.exp(2j * np.pi * np.outer(self._times, n) / self._period)

    def __len__(self):
        return len(self._times)

    def __getitem__(self, index):
        n = np.arange(self._elements)
        return np.exp(2j * np.pi * self._times[index] * n / self._period)

    @property
    def num_elements(self):
        return self._elements


def test_continuous_time_phase_source():
    panel, _, _, channel = _example_channel()
    ramp = RampSchedule(num_elements=panel.num_elements, period=1.0,
                        num_steps=4)
    # 内核只消费接口：与同一张 [T,N] 表构造的 PhaseSchedule 结果一致
    H_ramp = channel.apply(ramp)
    H_table = channel.apply(PhaseSchedule(ramp.as_complex()))
    assert np.array_equal(H_ramp, H_table)
    assert len(ramp) == 4 and ramp.num_elements == panel.num_elements
    # 接口自洽：__getitem__ 是 as_complex 的行；且源随时间推进
    assert np.array_equal(ramp[2], ramp.as_complex()[2])
    assert not np.array_equal(ramp[0], ramp[1])
