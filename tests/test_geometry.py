# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the free-space channel kernel."""

import numpy as np
import pytest

from sionna_ris.geometry import free_space_channel

# Coincidence threshold mirrored from the module; a leg shorter than this
# raises instead of producing inf.
_TINY = 1e-9


def test_sign_convention_pinned():
    # Review Focus #4：e^{+jkd} 符号钉死。λ=0.01，d=0.005 -> 相位 +pi/2
    a = np.array([[0.0, 0, 0]]); b = np.array([[0.005, 0, 0]])
    h = free_space_channel(a, b, wavelength=0.01, amplitude=1.0)
    assert h.shape == (1, 1)
    assert np.isclose(h[0, 0].real, 0.0, atol=1e-12)
    assert np.isclose(h[0, 0].imag, 1.0 / 0.005)   # e^{+j pi/2}=+j


def test_amplitude_law_parameters():
    a = np.array([[0.0, 0, 0]]); b = np.array([[2.0, 0, 0]])
    h = free_space_channel(a, b, wavelength=1.0, amplitude=np.sqrt(0.1), exponent=1.0)
    assert np.isclose(abs(h[0, 0]), np.sqrt(0.1) / 2.0)


def test_coincident_raises():
    # Review Focus #2：d -> 0 不许静默 inf
    a = np.array([[0.0, 0, 0]]); b = np.array([[0.0, 0, 0]])
    with pytest.raises(ValueError):
        free_space_channel(a, b, wavelength=0.01)
    # 擦边球：刚好在阈值之上不抛，刚好在阈值之下抛
    c = np.array([[_TINY, 0, 0]])
    with pytest.raises(ValueError):
        free_space_channel(a, c, wavelength=0.01)
    d = np.array([[2 * _TINY, 0, 0]])
    free_space_channel(a, d, wavelength=0.01)


def test_symmetry_of_distance():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 3)); b = rng.normal(size=(4, 3))
    h = free_space_channel(a, b, wavelength=0.01)
    assert np.allclose(abs(h), abs(free_space_channel(b, a, wavelength=0.01)).T)
