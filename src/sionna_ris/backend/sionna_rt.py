# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Sionna-rt backend: ray-traced occlusion and non-RIS path extraction.

The RIS per-element channels are computed by the module itself (same
geometry and amplitude law as the free-space backend); sionna contributes
occlusion (mitsuba ``ray_test`` against spherical occluders) and the
non-RIS path components (LOS and multipath) through its PathSolver.

Values extracted from sionna follow sionna's own convention
(``e^{-j2*pi*f*tau}``, i.e. the standard baseband channel). Combine them
with module outputs (``e^{+jkd}``) only after the boundary conversion the
spec pins (D13).
"""

from typing import Sequence

import numpy as np

from sionna_ris.backend.base import Backend, _occluder_masks
from sionna_ris.channel import RISChannel
from sionna_ris.geometry import free_space_channel
from sionna_ris.occlusion import Sphere

C = 299_792_458.0  # speed of light [m/s]


def _import_mitsuba():
    """Import mitsuba with an actionable error when it is missing."""
    try:
        import mitsuba as mi
    except ImportError as exc:
        raise RuntimeError(
            "SionnaRTBackend needs mitsuba; install the sionna extra "
            "(pip install 'sionna-ris[sionna]')") from exc
    return mi


class RayTestProvider:
    """Occlusion provider: mitsuba ``ray_test`` against spherical occluders.

    Builds its own mitsuba scene from the sphere list (the app's sionna
    scene is not involved), so the provider is variant-agnostic: it
    batches in packet variants (cuda/llvm AD) and loops in the scalar
    variant.

    Args:
        spheres: Occluders; an empty list leaves all legs open.
    """

    def __init__(self, spheres: Sequence[Sphere]):
        mi = _import_mitsuba()
        scene_dict = {"type": "scene"}
        for i, sphere in enumerate(spheres):
            center = [float(c) for c in sphere.center]
            scene_dict[f"sphere_{i}"] = {
                "type": "sphere",
                "to_world": mi.ScalarTransform4f.translate(center)
                .scale([float(sphere.radius)] * 3),
            }
        self._scene = mi.load_dict(scene_dict)
        self._scalar = "scalar" in mi.variant()

    def __call__(self, from_pts: np.ndarray, to_pts: np.ndarray,
                 occluders=None) -> np.ndarray:
        """Mask of shape ``[A, B]``: 1.0 open, 0.0 blocked.

        Mitsuba's ``maxt`` is in ray-parameter units along the ray
        direction, so the direction is normalized and ``maxt`` is the
        world-space leg length. Zero-length legs are treated as blocked
        without a query (they are degenerate for any distance criterion).
        """
        mi = _import_mitsuba()
        from_pts = np.asarray(from_pts, dtype=np.float32)
        to_pts = np.asarray(to_pts, dtype=np.float32)
        n_from, n_to = from_pts.shape[0], to_pts.shape[0]
        origins = np.repeat(from_pts, n_to, axis=0)          # [A*B, 3]
        dests = np.tile(to_pts, (n_from, 1))                 # [A*B, 3]
        seg = dests - origins
        lengths = np.linalg.norm(seg, axis=1)
        safe = lengths > 0
        direction = np.zeros_like(seg)
        direction[safe] = seg[safe] / lengths[safe, None]
        hit = np.zeros(n_from * n_to, dtype=bool)
        idx = np.flatnonzero(safe)
        if idx.size:
            sub_lengths = lengths[idx].astype(np.float32)
            if self._scalar:
                for k in idx:
                    ray = mi.Ray3f(mi.Point3f(origins[k]),
                                   mi.Vector3f(direction[k]))
                    ray.maxt = float(lengths[k])
                    hit[k] = bool(self._scene.ray_test(ray))
            else:
                ray = mi.Ray3f(
                    mi.Point3f(np.ascontiguousarray(origins[idx].T)),
                    mi.Vector3f(np.ascontiguousarray(direction[idx].T)))
                ray.maxt = mi.Float(sub_lengths)
                hit[idx] = np.asarray(
                    self._scene.ray_test(ray, coherent=False))
        return (~hit).astype(np.float64).reshape(n_from, n_to)


class SionnaRTBackend:
    """Per-element RIS channels with ray-traced occlusion.

    Args:
        scene: Optional sionna-rt scene, required only by
            :meth:`non_ris_paths`. The RIS occlusion path does not use it
            (occluders are the explicit sphere set).
    """

    def __init__(self, scene=None):
        self.scene = scene
        self._provider_cache = {}

    def _sphere_mask(self, from_pts, to_pts, spheres):
        key = tuple((tuple(np.round(s.center, 12)), s.radius) for s in spheres)
        if key not in self._provider_cache:
            self._provider_cache[key] = RayTestProvider(spheres)
        return self._provider_cache[key](from_pts, to_pts, spheres)

    def tx_to_elements(self,
                       tx_points: np.ndarray,
                       panel,
                       wavelength: float,
                       amplitude: float = 1.0,
                       exponent: float = 1.0,
                       occluders=None) -> np.ndarray:
        """TX endpoints to elements, shape ``[A, N]``, occlusion applied."""
        tx_points = np.asarray(tx_points, dtype=np.float64)
        h = free_space_channel(tx_points, panel.element_positions, wavelength,
                               amplitude=amplitude, exponent=exponent)
        mask_from, _ = _occluder_masks(tx_points, None,
                                       panel.element_positions, occluders,
                                       sphere_mask_fn=self._sphere_mask)
        if mask_from is not None:
            h = h * mask_from
        return h

    def elements_to_rx(self,
                       rx_points: np.ndarray,
                       panel,
                       wavelength: float,
                       amplitude: float = 1.0,
                       exponent: float = 1.0,
                       occluders=None) -> np.ndarray:
        """Elements to RX endpoints, shape ``[N, B]``, occlusion applied."""
        rx_points = np.asarray(rx_points, dtype=np.float64)
        h = free_space_channel(panel.element_positions, rx_points, wavelength,
                               amplitude=amplitude, exponent=exponent)
        _, mask_to = _occluder_masks(None, rx_points,
                                     panel.element_positions, occluders,
                                     sphere_mask_fn=self._sphere_mask)
        if mask_to is not None:
            h = h * mask_to
        return h

    def per_element_channels(self,
                             tx_points: np.ndarray,
                             rx_points: np.ndarray,
                             panel,
                             wavelength: float,
                             amplitude: float = 1.0,
                             exponent: float = 1.0,
                             occluders=None) -> RISChannel:
        """Both legs as one :class:`RISChannel`, occlusion applied."""
        tx_points = np.asarray(tx_points, dtype=np.float64)
        rx_points = np.asarray(rx_points, dtype=np.float64)
        h_tx = self.tx_to_elements(tx_points, panel, wavelength,
                                   amplitude=amplitude, exponent=exponent,
                                   occluders=occluders)
        h_rx = self.elements_to_rx(rx_points, panel, wavelength,
                                   amplitude=amplitude, exponent=exponent,
                                   occluders=occluders)
        return RISChannel(h_tx, h_rx, wavelength,
                          tx_points=tx_points,
                          element_points=panel.element_positions,
                          rx_points=rx_points)

    def non_ris_paths(self,
                      tx_name: str,
                      rx_name: str,
                      max_depth: int = 1,
                      samples_per_src: int = 1,
                      seed: int = 1) -> dict:
        """Extract non-RIS path components (LOS and multipath) from sionna.

        Args:
            tx_name: Name of the transmitter in the scene.
            rx_name: Name of the receiver in the scene.
            max_depth: Maximum interaction depth for the PathSolver.
            samples_per_src: Samples per source direction.
            seed: PathSolver seed.

        Returns:
            Dict with ``a`` (complex, sionna's ``e^{-j2*pi*f*tau}``
            convention), ``tau`` and ``doppler`` arrays from ``Paths``.

        Raises:
            ValueError: If no scene was given at construction.
        """
        if self.scene is None:
            raise ValueError("non_ris_paths needs a sionna-rt scene")
        from sionna.rt import PathSolver
        solver = PathSolver()
        paths = solver(self.scene, max_depth=max_depth,
                       samples_per_src=samples_per_src, los=True,
                       specular_reflection=max_depth > 0,
                       diffuse_reflection=False, refraction=False,
                       diffraction=False, seed=seed)
        a_re, a_im = paths.a
        return {
            "a": np.asarray(a_re) + 1j * np.asarray(a_im),
            "tau": np.asarray(paths.tau),
            "doppler": np.asarray(paths.doppler),
        }
