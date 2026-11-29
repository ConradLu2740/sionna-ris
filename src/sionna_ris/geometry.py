# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Free-space channel kernel for pairwise point sets."""

import numpy as np

# Legs shorter than this are treated as coincidence and raise instead of
# producing an infinite amplitude.
_MIN_LEG = 1e-9


def free_space_channel(from_pts: np.ndarray,
                       to_pts: np.ndarray,
                       wavelength: float,
                       amplitude: float = 1.0,
                       exponent: float = 1.0) -> np.ndarray:
    """Complex channel between two point sets.

    Computes ``amplitude * exp(+j*2*pi*d/wavelength) / d**exponent`` for
    every pair, where ``d`` is the Euclidean distance. The ``+j`` sign is
    the kernel's pinned passband convention (the steering/array convention
    used by the golden fixture); the sionna backend converts at its boundary.

    Args:
        from_pts: Source points, shape ``[A, 3]``.
        to_pts: Destination points, shape ``[B, 3]``.
        wavelength: Carrier wavelength in meters.
        amplitude: Amplitude-law constant.
        exponent: Distance exponent (1.0 for free-space field spreading).

    Returns:
        Complex channel, shape ``[A, B]``.

    Raises:
        ValueError: If ``amplitude``, ``exponent`` or ``wavelength`` is
            not positive, or if any leg is shorter than 1e-9 m.
    """
    from_pts = np.asarray(from_pts, dtype=np.float64)
    to_pts = np.asarray(to_pts, dtype=np.float64)
    if from_pts.ndim != 2 or from_pts.shape[1] != 3:
        raise ValueError(
            f"from_pts must have shape [A,3], got {from_pts.shape}")
    if to_pts.ndim != 2 or to_pts.shape[1] != 3:
        raise ValueError(f"to_pts must have shape [B,3], got {to_pts.shape}")
    if wavelength <= 0:
        raise ValueError(f"wavelength must be positive, got {wavelength}")
    if amplitude <= 0:
        raise ValueError(f"amplitude must be positive, got {amplitude}")
    if exponent <= 0:
        raise ValueError(f"exponent must be positive, got {exponent}")

    diff = from_pts[:, None, :] - to_pts[None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    if np.any(d < _MIN_LEG):
        raise ValueError(
            f"coincident or near-coincident points: "
            f"minimum leg {d.min():.3e} m "
            f"< {_MIN_LEG:.0e} m; the free-space law is singular there")
    return amplitude * np.exp(1j * 2.0 * np.pi * d / wavelength) / d ** exponent
