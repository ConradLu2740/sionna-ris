# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Backend protocol signature check."""

import pytest

from sionna_ris.backend.base import check_backend_signature
from sionna_ris.backend.free_space import FreeSpaceBackend


def test_free_space_backend_passes():
    # 正例：内置后端的参数名与 Backend 协议一致，校验静默通过
    check_backend_signature(FreeSpaceBackend())


def test_missing_method_raises():
    # 负例：缺一个方法 -> TypeError 点名缺少的方法
    class Partial:
        def tx_to_elements(self, tx_points, panel, wavelength,
                           amplitude=1.0, exponent=1.0, occluders=None):
            ...

        def elements_to_rx(self, rx_points, panel, wavelength,
                           amplitude=1.0, exponent=1.0, occluders=None):
            ...

    with pytest.raises(TypeError, match="per_element_channels"):
        check_backend_signature(Partial())


def test_renamed_parameter_raises():
    # 负例：参数名写错（occluders -> blockers）-> TypeError 报出差量
    class Misspelled:
        def tx_to_elements(self, tx_points, panel, wavelength,
                           amplitude=1.0, exponent=1.0, occluders=None):
            ...

        def elements_to_rx(self, rx_points, panel, wavelength,
                           amplitude=1.0, exponent=1.0, occluders=None):
            ...

        def per_element_channels(self, tx_points, rx_points, panel,
                                 wavelength, amplitude=1.0, exponent=1.0,
                                 blockers=None):
            ...

    with pytest.raises(TypeError, match="occluders"):
        check_backend_signature(Misspelled())
