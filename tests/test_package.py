# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Package-level smoke test."""


def test_version():
    import sionna_ris

    assert sionna_ris.__version__ == "0.2.0"
