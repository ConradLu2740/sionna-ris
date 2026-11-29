# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for PhaseSchedule: radians/complex input, validation, sequence API."""

import numpy as np
import pytest

from sionna_ris.phase import PhaseSchedule


def test_radians_to_complex():
    sched = PhaseSchedule(np.array([[0.0, np.pi]]))       # T=1, N=2
    got = sched.as_complex()
    assert np.allclose(got, [[1.0 + 0j, -1.0 + 0j]])


def test_complex_passthrough():
    z = np.array([[1 + 1j, 2 + 0j]])
    assert np.array_equal(PhaseSchedule(z).as_complex(), z)


def test_num_elements_and_len():
    sched = PhaseSchedule(np.zeros((7, 32)))
    assert len(sched) == 7 and sched.num_elements == 32


def test_validation_errors():
    # Review Focus #3：形状错误必须报错
    with pytest.raises(ValueError):
        PhaseSchedule(np.zeros(32))                 # 1-D
    with pytest.raises(ValueError):
        PhaseSchedule(np.zeros((0, 32)))            # T=0
    with pytest.raises(ValueError):
        PhaseSchedule(np.array([["a", "b"]]))       # 非数值
