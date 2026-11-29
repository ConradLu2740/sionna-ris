# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for RISChannel composition and CIR."""

import numpy as np
import pytest

from sionna_ris.channel import RISChannel
from sionna_ris.geometry import free_space_channel
from sionna_ris.phase import PhaseSchedule

C = 3e8


def _two_element_case():
    tx = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    el = np.array([[0.0, 1, 0], [0.0, -1, 0]])
    rx = np.array([[0.0, 2, 0]])
    return tx, el, rx


def test_apply_matches_manual_sum():
    tx, el, rx = _two_element_case()
    lam = 0.01
    h_tx = free_space_channel(tx, el, lam)      # [2,2]
    h_rx = free_space_channel(rx, el, lam).T    # [2,1]
    ch = RISChannel(h_tx, h_rx, lam)
    sched = PhaseSchedule(np.array([[0.0, 0.0]]))
    H = ch.apply(sched)                          # [1,1,2]
    assert H.shape == (1, 1, 2)
    manual = (h_tx * h_rx[:, 0][None, :]).sum(axis=1)   # Φ=I，按 spec 公式逐项
    assert np.allclose(H[0, 0], manual)


def test_n_squared_gain_with_conjugate_phases():
    # N 个阵元、共轭相位 -> |H| 约为单阵元（同几何、零相位）的 N 倍
    n = 8
    el = np.zeros((n, 3)); el[:, 0] = np.arange(n) * 0.005
    tx = np.array([[-10.0, 0, 0.0]]); rx = np.array([[10.0, 0, 0.0]])
    lam = 0.01
    h_tx = free_space_channel(tx, el, lam); h_rx = free_space_channel(rx, el, lam).T
    ch = RISChannel(h_tx, h_rx, lam)
    conj_phase = -np.angle(h_tx[0] * h_rx[:, 0])          # 共轭匹配
    H = ch.apply(PhaseSchedule(conj_phase[None, :]))[0, 0, 0]
    single = abs(h_rx[0, 0] * h_tx[0, 0])                  # 单阵元、零相位
    assert np.isclose(abs(H), n * single, rtol=0.05)


def test_reciprocity_under_endpoint_exchange():
    rng = np.random.default_rng(1)
    tx = rng.normal(size=(3, 3)); rx = rng.normal(size=(4, 3))
    el = rng.normal(size=(5, 3)); lam = 0.01
    h_tx = free_space_channel(tx, el, lam); h_rx = free_space_channel(rx, el, lam).T
    H = RISChannel(h_tx, h_rx, lam).apply(PhaseSchedule(np.zeros((2, 5))))
    H_swapped = RISChannel(h_rx.T, h_tx.T, lam).apply(PhaseSchedule(np.zeros((2, 5))))
    assert np.allclose(H, np.swapaxes(H_swapped, 1, 2))   # 交换收发 -> 转置


def test_cir_positive_delays():
    tx = np.array([[0.0, 0, 0]]); rx = np.array([[3.0, 0, 0]])
    el = np.array([[1.0, 1.0, 0], [2.0, 0.5, 0]])
    lam = 0.01
    ch = RISChannel(free_space_channel(tx, el, lam),
                    free_space_channel(rx, el, lam).T, lam,
                    tx_points=tx, element_points=el, rx_points=rx)
    delays, amps = ch.cir()
    expected = np.sort([(np.sqrt(2.0) + np.sqrt(5.0)) / C,
                        (np.sqrt(4.25) + np.sqrt(1.25)) / C])
    assert np.all(delays >= 0)                              # Review Focus #4：时延全正
    assert np.allclose(np.sort(delays[0, 0]), expected)
    assert amps.shape == (1, 1, 2)
    assert np.allclose(amps[0, 0], ch.h_tx[0] * ch.h_rx[:, 0])


def test_cir_without_geometry_raises():
    tx, el, rx = _two_element_case()
    lam = 0.01
    ch = RISChannel(free_space_channel(tx, el, lam),
                    free_space_channel(rx, el, lam).T, lam)
    with pytest.raises(ValueError):
        ch.cir()


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):  # N 对不上
        RISChannel(np.ones((2, 3), dtype=complex),
                   np.ones((4, 1), dtype=complex), 0.01)
