#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Extract the golden fixture from the zy-lwd reference pipeline.

Runs ONCE, in an environment that has the zy-lwd project available (torch
plus the reference code); the produced ``tests/golden/zy_lwd_v1.npz`` is
what CI consumes. CI must not depend on zy-lwd.

Usage:
    python tools/extract_golden.py [--zy-lwd PATH] [--out PATH] [--scene 0]

The fixture reproduces, for one deterministic scene (scene 0 by default):

- the real phase schedule: frame 0 all-zero plus 7 template frames from
  ``runs_template_ceiling_seed21/template.pth`` (key ``phis``, shape
  ``[7, 32]``) — the schedule that built the paper's condition cache;
- the reference link matrices under the ``signal_y_batch`` convention
  (AP<->IRS legs unmasked, all other legs masked);
- the composed two-hop channel at frame 0 (unmasked composition; the
  masked four-hop composition lives in the zy-lwd adapter example).

A cross-check against the reference project's condition cache
(``notes/_probe_t2_cond.pt``) is printed when that file exists.
"""

import argparse
import os
import sys

import numpy as np
import torch

DEFAULT_ZY_LWD = r"C:\ai-workspace\qoder\zy-lwd\sensing_reconstruction"
G_OLD = 8.2337  # reference transmit-signal scale (from _build_cond_cache.py)


def load_reference(zy_lwd):
    """Import the reference pipeline modules from the zy-lwd project."""
    core = os.path.join(zy_lwd, "core")
    ch4 = os.path.join(core, "ch4")
    for path in (core, ch4):
        if path not in sys.path:
            sys.path.insert(0, path)
    import setup  # noqa: E402  (path set up above)
    import data_ch4 as d4  # noqa: E402
    return setup, d4


def unpack_scene_masks(zy_lwd, scene):
    """Unpack the bit-packed occlusion masks of one scene."""
    import train_ch4  # noqa: E402  (only for the file paths and key list)

    z = np.load(train_ch4.MASK_FILE)
    packed = {k: z[k][scene] for k in train_ch4.MASK_KEYS}
    shapes = {
        "A_S": (train_ch4.setup.ROI_Number, len(train_ch4.D4.chapter4_aps())),
        "S_A": (train_ch4.setup.ROI_Number, len(train_ch4.D4.chapter4_aps())),
        "S_R": (train_ch4.setup.ROI_Number, train_ch4.setup.IRS_total),
        "R_S": (train_ch4.setup.ROI_Number, train_ch4.setup.IRS_total),
        "A_R": (train_ch4.setup.IRS_total, len(train_ch4.D4.chapter4_aps())),
    }
    return {k: np.unpackbits(packed[k]).reshape(shapes[k]).astype(np.float32)
            for k in train_ch4.MASK_KEYS}


def _phase_diag(phi, a_r):
    """(S_R diag(exp(1j*phi)) A_R) without materializing the diagonal."""
    return np.exp(1j * phi)[:, None] * a_r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zy-lwd", default=DEFAULT_ZY_LWD)
    parser.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "tests", "golden", "zy_lwd_v1.npz"))
    parser.add_argument("--scene", type=int, default=0)
    args = parser.parse_args()

    setup, d4 = load_reference(args.zy_lwd)

    # --- phase schedule: frame 0 zeros + 7 template frames -------------
    template = torch.load(
        os.path.join(args.zy_lwd, "core", "runs_template_ceiling_seed21",
                     "template.pth"),
        map_location="cpu", weights_only=True)
    phis_tpl = template["phis"].numpy().astype(np.float64)     # [7, 32]
    assert phis_tpl.shape == (setup.Tau - 1, setup.IRS_total), phis_tpl.shape
    schedule = np.zeros((setup.Tau, setup.IRS_total), dtype=np.float64)
    schedule[1:] = phis_tpl

    # --- scene 0: voxels and occlusion masks ---------------------------
    roi_u8 = torch.load(os.path.join(args.zy_lwd, "notes",
                                     "ch4_rois_6464_uint8.pt"),
                        map_location="cpu", weights_only=True)
    roi = roi_u8[args.scene].numpy().astype("float32")          # [16,16,16]
    masks = unpack_scene_masks(args.zy_lwd, args.scene)

    # --- geometry -------------------------------------------------------
    H, P, aps, irs = d4.precompute_ch4(device="cpu")

    def np64(x):
        return np.asarray(x.detach().cpu().numpy(), dtype=np.complex128)

    A_R_raw = np64(H["A_R"])                                    # [32,12]
    S_R_raw = np64(H["S_R"])                                    # [4096,32]

    # --- reference口径: signal_y_batch ----------------------------------
    # A_R unmasked; S_R masked by v["S_R"].
    S_R_masked = S_R_raw * masks["S_R"]

    # Composed two-hop channel, panel 0 (first 16 elements), UNMASKED
    # composition: (S_R_raw diag(Phi(t)) A_R_raw). Frame 0 is all-zero
    # phases (the convention's default frame); frame 1 is the first
    # non-zero frame and pins the phase-sign convention.
    H_t0 = S_R_raw[:, :16] @ _phase_diag(schedule[0, :16], A_R_raw[:16])
    H_t1 = S_R_raw[:, :16] @ _phase_diag(schedule[1, :16], A_R_raw[:16])

    # --- reference condition feature at frame 0 (cross-check) ----------
    X = (torch.ones(12, 1, dtype=torch.complex64) / 4.0 * G_OLD)
    v_batch = {k: torch.tensor(v, dtype=torch.float32)[None]
               for k, v in masks.items()}
    y = d4.signal_y_batch(roi[None], torch.tensor(schedule[0])[None].float(),
                          X, H, P, aps, irs, v_batch, 0.01, "cpu",
                          add_noise=False)[:, :, 0]              # [12,1]
    cond_frame0 = np.concatenate([
        X.real.reshape(-1).numpy(), X.imag.reshape(-1).numpy(),
        y.real.reshape(-1).numpy(), y.imag.reshape(-1).numpy(),
        schedule[0]]).astype(np.float64)                         # [80]

    # --- cross-check against the reference condition cache ------------
    # NOTE: the reference cache is noisy by design — `_build_cond_cache.py`
    # calls `signal_y_batch` without `add_noise=False`, so its `y` carries
    # observation noise with std sqrt(power_sigma) = 0.1. The fixture stores
    # the noiseless observation (what the module reproduces); the cross-check
    # therefore asserts X/phi exactly and `y` within the noise envelope.
    cache_path = os.path.join(args.zy_lwd, "notes", "_probe_t2_cond.pt")
    if os.path.exists(cache_path):
        z = torch.load(cache_path, map_location="cpu", weights_only=True)
        ref = z["tr"][args.scene, 0].numpy().astype(np.float64)
        x_phi_diff = max(np.abs(cond_frame0[:24] - ref[:24]).max(),
                         np.abs(cond_frame0[48:] - ref[48:]).max())
        y_diff = cond_frame0[24:48] - ref[24:48]
        noise_std = np.sqrt(0.01)
        print(f"[cross-check] X/phi max |diff| = {x_phi_diff:.3e} (expect 0)")
        print(f"[cross-check] y diff mean {y_diff.mean():+.3e}, "
              f"std {y_diff.std():.3e} (noise std {noise_std:.3f})")
        if x_phi_diff > 1e-6:
            print("[cross-check] ERROR: X/phi mismatch; check scene/口径")
        if not (0.4 * noise_std < y_diff.std() < 2.0 * noise_std):
            print("[cross-check] WARNING: y diff not noise-like; "
                  "check roi/masks/geometry")

    # --- save -----------------------------------------------------------
    np.savez(
        args.out,
        panel_centers=np.array([[1.0, 2.0, 1.5], [-1.0, -1.0, 1.5]]),
        aps=np.asarray(aps, dtype=np.float64),
        roi_centers=np.asarray(P, dtype=np.float64),
        irs_elements=np.asarray(irs, dtype=np.float64),
        phase_schedule=schedule,
        A_R_raw=A_R_raw,
        S_R_raw=S_R_raw,
        S_R_masked=S_R_masked,
        v_S_R=masks["S_R"].astype(np.float64),
        # 直连链路（ROI<->AP，不经 RIS）与其余掩码：适配 example 拼 H_s 用
        roi_occ=roi.reshape(-1).astype(np.float64),
        v_A_S=masks["A_S"].astype(np.float64),
        v_S_A=masks["S_A"].astype(np.float64),
        v_R_S=masks["R_S"].astype(np.float64),
        expected_H_t0=H_t0,
        expected_H_t1=H_t1,
        cond_feature=cond_frame0,
    )
    print(f"[extract] wrote {args.out}")
    for key in ("A_R_raw", "S_R_raw", "S_R_masked", "expected_H_t0",
                "cond_feature", "phase_schedule"):
        print(f"  {key}: {np.load(args.out)[key].shape}")


if __name__ == "__main__":
    main()
