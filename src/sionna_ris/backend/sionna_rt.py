# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Sionna-rt backend: ray-traced occlusion and non-RIS path extraction.

The RIS per-element channels are computed by the module itself (same
geometry and amplitude law as the free-space backend); sionna contributes
occlusion (mitsuba ``ray_test`` against spherical and mesh occluders)
and the non-RIS path components (LOS and multipath) through its
PathSolver.

Values extracted from sionna follow sionna's own convention
(``e^{-j2*pi*f*tau}``, i.e. the standard baseband channel). Combine them
with module outputs (``e^{+jkd}``) only after the boundary conversion the
spec pins (D13).
"""

from collections import OrderedDict
from typing import Sequence, Union

import numpy as np

from sionna_ris.backend.base import _occluder_masks, apply_element_factor
from sionna_ris.channel import RISChannel
from sionna_ris.geometry import free_space_channel
from sionna_ris.occlusion import Mesh, Sphere

C = 299_792_458.0  # speed of light [m/s]

# Upper bound on cached RayTestProviders per backend. Every occluder set
# costs one mitsuba scene, so an unbounded cache leaks memory on animated
# occluders (a new sphere set every frame). Excess entries are evicted in
# insertion order (FIFO).
_PROVIDER_CACHE_LIMIT = 32


def _import_mitsuba():
    """Import mitsuba with an actionable error when it is missing."""
    # Imported lazily on purpose: mitsuba is an optional dependency (the
    # sionna extra), and importing this module must not require it.
    # pylint: disable=import-outside-toplevel
    try:
        import mitsuba as mi
    except ImportError as exc:
        raise RuntimeError(
            "SionnaRTBackend needs mitsuba; install the sionna extra "
            "(pip install 'sionna-ris[sionna]')") from exc
    return mi


def _select_pair(arr: np.ndarray, rx_idx: int, tx_idx: int) -> np.ndarray:
    """Select one device pair from a ``Paths`` array.

    ``a`` is 5-D ``[rx, rx_ant, tx, tx_ant, paths]``; ``tau`` and
    ``doppler`` are 3-D ``[rx, tx, paths]``.
    """
    if arr.ndim == 5:
        return arr[rx_idx, :, tx_idx, :, :]
    if arr.ndim == 3:
        return arr[rx_idx, tx_idx, :]
    raise ValueError(f"unexpected Paths array rank {arr.ndim}")


def _mesh_entry(source) -> dict:
    """Scene-dict child entry for a :class:`Mesh` source.

    A dict source is nested as its own child entry: mitsuba reads the
    child's ``"type"`` key as the shape plugin name, so it does not
    collide with the scene's ``"type": "scene"``. A path source becomes
    a ``mesh`` plugin loading the file.
    """
    if isinstance(source, dict):
        return dict(source)
    return {"type": "mesh", "filename": str(source)}


def _freeze(value):
    """Recursively convert ``value`` into a hashable, comparable form.

    Dicts become sorted ``(key, value)`` tuples, sequences become
    tuples; anything else that is not a plain scalar (e.g. a mitsuba
    transform inside a shape dict) is reduced to its ``repr`` so equal
    sources yield equal cache keys.
    """
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, (str, bytes, bool, int, float, complex)) \
            or value is None:
        return value
    return repr(value)


def _mesh_geometry(source) -> tuple:
    """Hashable cache-key fragment for a :class:`Mesh` source.

    Paths are keyed by their string form; dicts are frozen into sorted
    ``(key, value)`` tuples (nested), so two equal sources share one
    cache entry.
    """
    if isinstance(source, dict):
        return ("dict", _freeze(source))
    return ("path", str(source))


def _provider_key(occluders: Sequence[Union[Sphere, Mesh]], variant: str):
    """Cache key for a :class:`RayTestProvider` of ``occluders``.

    The key is ``(variant, geometry)``: the mitsuba variant is part of
    it because a provider's scene is bound to the variant that was
    active when the scene was built. Caching on geometry alone would
    keep serving a stale scene after ``mi.set_variant`` switched the
    active variant (issue #5).

    Sphere fragments keep their ``(center, radius)`` form; a mesh
    contributes a hashable form of its source, so mixed occluder lists
    (spheres and meshes in one list) cache correctly too.
    """
    geometry = tuple(
        _mesh_geometry(o.source) if isinstance(o, Mesh)
        else (tuple(np.round(o.center, 12)), o.radius)
        for o in occluders)
    return (variant, geometry)


class RayTestProvider:
    """Occlusion provider: mitsuba ``ray_test`` against the occluders.

    Builds its own mitsuba scene from the occluder list (the app's
    sionna scene is not involved): spheres become ``sphere`` children,
    meshes become their source's shape (a file-loaded ``mesh`` or an
    inline shape dict). The scene is bound to the mitsuba variant
    active at construction: the provider batches in packet variants
    (cuda/llvm AD) and loops in the scalar variant.

    Args:
        occluders: Occluders; an empty list leaves all legs open.
            Spheres and meshes may be mixed in one list.
    """

    def __init__(self, occluders: Sequence[Union[Sphere, Mesh]]):
        mi = _import_mitsuba()
        scene_dict = {"type": "scene"}
        for i, occluder in enumerate(occluders):
            if isinstance(occluder, Mesh):
                scene_dict[f"mesh_{i}"] = _mesh_entry(occluder.source)
            else:
                center = [float(c) for c in occluder.center]
                scene_dict[f"sphere_{i}"] = {
                    "type": "sphere",
                    "to_world": mi.ScalarTransform4f.translate(center)
                    .scale([float(occluder.radius)] * 3),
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
            (occluders are the explicit sphere/mesh set).
    """

    def __init__(self, scene=None):
        self.scene = scene
        # OrderedDict so the oldest inserted provider can be evicted in
        # O(1) once the cache exceeds _PROVIDER_CACHE_LIMIT.
        self._provider_cache = OrderedDict()

    def _sphere_mask(self, from_pts, to_pts, occluders):
        mi = _import_mitsuba()
        key = _provider_key(occluders, mi.variant())
        if key not in self._provider_cache:
            self._provider_cache[key] = RayTestProvider(occluders)
            while len(self._provider_cache) > _PROVIDER_CACHE_LIMIT:
                self._provider_cache.popitem(last=False)
        return self._provider_cache[key](from_pts, to_pts, occluders)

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
        h = apply_element_factor(h, tx_points, panel.element_positions, panel)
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
        h = apply_element_factor(h, panel.element_positions, rx_points, panel)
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
                      seed: int = 1,
                      convention: str = "sionna") -> dict:
        """Extract non-RIS path components (LOS and multipath) from sionna.

        Warning: the defaults only guarantee the LOS path. The default
        ``samples_per_src=1`` samples a single direction per source,
        which reliably finds LOS but typically misses specular and
        multipath paths; those need ``samples_per_src >= 1e5``. The
        default ``max_depth=1`` means LOS plus a single bounce; a
        double bounce requires passing ``max_depth=2`` explicitly.

        Warning: the object indices in the PathSolver's
        ``paths.objects`` are opaque IDs and do not follow the name
        order of ``sorted(scene.objects)``; map them to names via
        ``scene.objects[name].object_id`` and, when debugging,
        calibrate against a known path first.

        Args:
            tx_name: Name of the transmitter in the scene.
            rx_name: Name of the receiver in the scene.
            max_depth: Maximum interaction depth for the PathSolver.
            samples_per_src: Samples per source direction.
            seed: PathSolver seed.
            convention: ``"sionna"`` returns sionna's raw ``a`` (path
                amplitude only; the full channel is
                ``a * exp(-j*2*pi*f*tau)`` with the scene frequency).
                ``"module"`` converts at the boundary to this module's
                passband ``e^{+jkd}`` convention, returning
                ``a * exp(+j*2*pi*f*tau)``, so the two can be summed
                directly. Amplitude calibration (sionna's field
                normalization vs the module's amplitude law) remains the
                caller's job and is a positive real factor.

        Returns:
            Dict with ``a`` (complex), ``tau`` and ``doppler`` arrays of
            the selected device pair. ``a`` is shaped
            ``[rx_ant, tx_ant, paths]`` (``[1, 1, paths]`` for
            single-antenna devices); ``tau`` and ``doppler`` are 1-D
            ``[paths]``.

        Raises:
            ValueError: If no scene was given at construction, a device
                name is not in the scene, or ``convention`` is unknown.
        """
        if convention not in ("sionna", "module"):
            raise ValueError(
                f"convention must be 'sionna' or 'module', got {convention!r}")
        if self.scene is None:
            raise ValueError("non_ris_paths needs a sionna-rt scene")
        # Imported lazily on purpose: sionna-rt is an optional dependency.
        # pylint: disable=import-outside-toplevel
        from sionna.rt import PathSolver
        tx_idx = self._device_index(self.scene.transmitters, tx_name,
                                    "transmitter")
        rx_idx = self._device_index(self.scene.receivers, rx_name,
                                    "receiver")
        solver = PathSolver()
        paths = solver(self.scene, max_depth=max_depth,
                       samples_per_src=samples_per_src, los=True,
                       specular_reflection=max_depth > 0,
                       diffuse_reflection=False, refraction=False,
                       diffraction=False, seed=seed)
        a_re, a_im = paths.a
        # ``a`` is 5-D [rx, rx_ant, tx, tx_ant, paths]; ``tau``/``doppler``
        # are 3-D [rx, tx, paths]. Select the requested device pair.
        a = _select_pair(np.asarray(a_re) + 1j * np.asarray(a_im),
                         rx_idx, tx_idx)
        tau = _select_pair(np.asarray(paths.tau), rx_idx, tx_idx)
        if convention == "module":
            # Boundary conversion pinned by the spec (D13): sionna's full
            # channel is a * exp(-j*2*pi*f*tau); the module's passband
            # convention is the conjugate phase, a * exp(+j*2*pi*f*tau).
            # scene.frequency is a drjit scalar; take it to a Python float.
            freq = float(np.asarray(self.scene.frequency).item())
            a = a * np.exp(1j * 2.0 * np.pi * freq * tau)
        doppler = _select_pair(np.asarray(paths.doppler), rx_idx, tx_idx)
        return {"a": a, "tau": tau, "doppler": doppler}

    @staticmethod
    def _device_index(devices, name, kind):
        """Index of a named device within the scene's device collection.

        ``Scene.transmitters`` / ``Scene.receivers`` are ordered mappings
        from name to device, and the PathSolver's output axes follow that
        order.
        """
        if isinstance(devices, dict):
            if name not in devices:
                raise ValueError(f"{kind} '{name}' not found in scene")
            return list(devices).index(name)
        for i, device in enumerate(devices):
            if device.name == name:
                return i
        raise ValueError(f"{kind} '{name}' not found in scene")
