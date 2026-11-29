# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""CI wrapper for the zy-lwd adapter example.

Runs the example as a script (its real entry point) and asserts the
1e-4 gate; the example itself prints the measured errors.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_zy_lwd_adapter_example():
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "zy_lwd_adapter.py")],
        capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout
    assert "max rel err" in result.stdout
