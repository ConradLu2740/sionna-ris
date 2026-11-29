# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""RIS/IRS channel modeling module for NVIDIA Sionna RT."""

from sionna_ris.backend import FreeSpaceBackend, SionnaRTBackend
from sionna_ris.channel import RISChannel
from sionna_ris.geometry import free_space_channel
from sionna_ris.occlusion import (ExternalMaskProvider, Sphere,
                                  mask_from_spheres)
from sionna_ris.panel import PanelSpec
from sionna_ris.phase import PhaseSchedule

__version__ = "0.1.0"

__all__ = [
    "FreeSpaceBackend",
    "SionnaRTBackend",
    "RISChannel",
    "free_space_channel",
    "ExternalMaskProvider",
    "Sphere",
    "mask_from_spheres",
    "PanelSpec",
    "PhaseSchedule",
    "__version__",
]
