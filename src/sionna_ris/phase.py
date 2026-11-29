# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Frame-level phase schedule for RIS elements."""

import numpy as np


class PhaseSchedule:
    """A sequence of per-element phase configurations.

    The schedule is a ``[T, N]`` array: ``T`` configurations (one per frame
    in v1) of ``N`` element phases. Phases are either radians (real input,
    converted to unit-magnitude complex factors) or complex factors
    (passed through). The class is a plain sequence over configurations;
    "frame" is deliberately not part of the kernel's vocabulary so that a
    future continuous-time source can implement the same interface.

    Args:
        phases: ``[T, N]`` array of radians (real dtype) or complex factors.
    """

    def __init__(self, phases: np.ndarray):
        phases = np.asarray(phases)
        if phases.ndim != 2:
            raise ValueError(
                f"phases must be 2-D [T,N], got shape {phases.shape}")
        if phases.shape[0] < 1 or phases.shape[1] < 1:
            raise ValueError(
                f"phases must be non-empty [T,N], got shape {phases.shape}")
        if np.iscomplexobj(phases):
            self._complex = phases.astype(np.complex128)
        else:
            if not np.issubdtype(phases.dtype, np.number):
                raise ValueError(
                    f"phases must be numeric, got dtype {phases.dtype}")
            self._complex = np.exp(1j * phases.astype(np.float64))

    def as_complex(self) -> np.ndarray:
        """Phase factors, shape ``[T, N]``, complex128."""
        return self._complex

    def __len__(self) -> int:
        return int(self._complex.shape[0])

    def __getitem__(self, index: int) -> np.ndarray:
        """Phase factors of configuration ``index``, shape ``[N]``."""
        return self._complex[index]

    @property
    def num_elements(self) -> int:
        """Number of elements ``N``."""
        return int(self._complex.shape[1])
