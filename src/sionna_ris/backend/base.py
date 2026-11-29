# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Backend protocol for per-element RIS channels."""

from collections.abc import Sequence
from inspect import signature
from typing import Protocol, runtime_checkable

import numpy as np

from sionna_ris.channel import RISChannel
from sionna_ris.occlusion import mask_from_spheres
from sionna_ris.panel import PanelSpec


@runtime_checkable
class Backend(Protocol):
    """Produces per-element RIS channels from geometry.

    Two implementations exist: :class:`FreeSpaceBackend` (pure numpy) and
    the sionna-rt backend (ray-traced occlusion). Both share the three
    methods below; ``per_element_channels`` is the convenience combo of
    the two building-block methods.
    """

    def tx_to_elements(self,
                       tx_points: np.ndarray,
                       panel: PanelSpec,
                       wavelength: float,
                       amplitude: float = 1.0,
                       exponent: float = 1.0,
                       occluders=None) -> np.ndarray:
        """TX endpoints to elements, shape ``[A, N]``."""
        ...

    def elements_to_rx(self,
                       rx_points: np.ndarray,
                       panel: PanelSpec,
                       wavelength: float,
                       amplitude: float = 1.0,
                       exponent: float = 1.0,
                       occluders=None) -> np.ndarray:
        """Elements to RX endpoints, shape ``[N, B]``."""
        ...

    def per_element_channels(self,
                             tx_points: np.ndarray,
                             rx_points: np.ndarray,
                             panel: PanelSpec,
                             wavelength: float,
                             amplitude: float = 1.0,
                             exponent: float = 1.0,
                             occluders=None) -> RISChannel:
        """Both building blocks as one :class:`RISChannel`."""
        ...


_BACKEND_METHODS = ("tx_to_elements", "elements_to_rx",
                    "per_element_channels")


def _parameter_names(func) -> set:
    """Parameter names of ``func``, ignoring ``self``."""
    return {name for name in signature(func).parameters if name != "self"}


def check_backend_signature(backend: Backend):
    """Verify a backend against the :class:`Backend` protocol signatures.

    ``runtime_checkable`` only checks that the method names exist; a
    third-party backend that misspells a parameter passes that check and
    fails later, deep inside an ``einsum``. This compares the parameter
    name sets of the three protocol methods (the source of truth is the
    :class:`Backend` definition in this module) against ``backend``'s
    implementations, so a wrong name is reported at wiring time.

    Args:
        backend: Object expected to implement :class:`Backend`.

    Raises:
        TypeError: If a method is missing or its parameter names differ
            from the protocol's.
    """
    for name in _BACKEND_METHODS:
        expected = _parameter_names(getattr(Backend, name))
        method = getattr(backend, name, None)
        if method is None:
            raise TypeError(
                f"backend {type(backend).__name__} is missing method "
                f"'{name}' required by the Backend protocol")
        actual = _parameter_names(method)
        if actual != expected:
            raise TypeError(
                f"{type(backend).__name__}.{name} parameter names "
                f"{sorted(actual)} do not match the Backend protocol "
                f"{sorted(expected)} (missing {sorted(expected - actual)}, "
                f"unexpected {sorted(actual - expected)})")


_MIN_LEG = 1e-9  # mirrored from geometry; legs shorter than this are singular


def apply_element_factor(h, from_pts, to_pts, panel):
    """Multiply a leg's channel by the panel's element factor, if any.

    ``panel.element_factor`` is evaluated once per (endpoint, element)
    pair with the leg's propagation direction and its reverse:
    ``k_in = (to - from)/d`` (incident at the element) and
    ``k_out = (from - to)/d`` (reradiated). The callable must be
    vectorized: it receives arrays of shape ``[..., 3]`` and returns an
    array broadcastable to the pair shape.

    Args:
        h: Leg channel, shape ``[A, B]`` (endpoints by elements).
        from_pts: Leg start points, shape ``[A, 3]``.
        to_pts: Leg end points, shape ``[B, 3]``.
        panel: Panel whose ``element_factor`` is applied; ``None``
            (isotropic) returns ``h`` unchanged.

    Returns:
        The factored channel, shape ``[A, B]``.

    Raises:
        ValueError: If any leg is shorter than 1e-9 m.
    """
    if panel.element_factor is None:
        return h
    from_pts = np.asarray(from_pts, dtype=np.float64)
    to_pts = np.asarray(to_pts, dtype=np.float64)
    diff = to_pts[None, :, :] - from_pts[:, None, :]            # [A,B,3]
    d = np.linalg.norm(diff, axis=-1)
    if np.any(d < _MIN_LEG):
        raise ValueError(
            f"coincident or near-coincident points: "
            f"minimum leg {d.min():.3e} m")
    k_in = diff / d[..., None]
    factor = np.asarray(panel.element_factor(k_in, -k_in), dtype=np.float64)
    return h * factor


def _occluder_masks(from_pts, to_pts, elements, occluders,
                    sphere_mask_fn=mask_from_spheres):
    """Resolve ``occluders`` to ``(mask_from, mask_to)`` or ``(None, None)``.

    ``occluders`` is either a sequence of :class:`Sphere` (or
    :class:`Mesh` for backends that ray-trace, e.g. the sionna backend),
    masked through ``sphere_mask_fn`` per leg so a backend can swap the
    numpy criterion for ray tracing, or an
    :class:`ExternalMaskProvider` (precomputed per-leg masks). Either
    endpoint may be ``None`` when only one leg is needed; that leg's
    mask is then ``None``.

    Raises:
        ValueError: If ``occluders`` is neither a sequence of
            spheres/meshes nor a provider exposing ``tx_mask`` /
            ``rx_mask`` (e.g. a bare :class:`Sphere` or a generator),
            or if a supplied mask shape does not match the endpoint and
            element counts.
    """
    if occluders is None:
        return None, None
    if isinstance(occluders, Sequence) \
            and not isinstance(occluders, (str, bytes)):
        spheres = list(occluders)
        mask_from = (sphere_mask_fn(from_pts, elements, spheres)
                     if from_pts is not None else None)
        mask_to = (sphere_mask_fn(to_pts, elements, spheres).T
                   if to_pts is not None else None)
        return mask_from, mask_to
    # Not a sphere sequence: only a provider exposing tx_mask / rx_mask
    # (e.g. ExternalMaskProvider) is acceptable. Anything else (a bare
    # Sphere, a generator, a raw masks dict) would fail below with an
    # opaque AttributeError, so reject it here with an actionable
    # message instead.
    if not (hasattr(occluders, "tx_mask") and hasattr(occluders, "rx_mask")):
        raise ValueError(
            f"occluders must be a sequence of Sphere or Mesh (the "
            f"latter for ray-tracing backends only) or a provider "
            f"exposing tx_mask/rx_mask (e.g. ExternalMaskProvider); "
            f"got {type(occluders).__name__}. Wrap a single sphere as "
            f"[Sphere(...)].")
    # ExternalMaskProvider (or anything exposing tx_mask / rx_mask).
    # Validate against the actual point counts: numpy broadcasting a
    # mis-shaped mask would silently zero legs that should stay open.
    mask_from = mask_to = None
    if from_pts is not None:
        mask_from = occluders.tx_mask
        expected = (len(from_pts), len(elements))
        if mask_from.shape != expected:
            raise ValueError(
                f"tx mask shape {mask_from.shape} does not match "
                f"(endpoints, elements) {expected}")
    if to_pts is not None:
        mask_to = occluders.rx_mask
        expected = (len(elements), len(to_pts))
        if mask_to.shape != expected:
            raise ValueError(
                f"rx mask shape {mask_to.shape} does not match "
                f"(elements, endpoints) {expected}")
    return mask_from, mask_to
