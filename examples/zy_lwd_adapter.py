#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""zy-lwd adapter: feed the paper's condition pipeline from sionna-ris.

This is the first application of the module. It rebuilds, for one vendored
scene, the link matrices of the IRS-assisted point-cloud reconstruction
pipeline (``data_ch4``) from sionna-ris building blocks:

- RIS links (AP<->IRS elements, IRS<->ROI) come from the module's
  ``FreeSpaceBackend`` (per-element two-hop channels);
- direct links (ROI<->AP) come from the module's ``free_space_channel``
  kernel with the vendored occlusion masks;
- the composition follows the paper's (4-8): ``H_s = H_SR + H_SI1 +
  H_SI2`` with the ``signal_y_batch`` convention (AP<->IRS legs
  unmasked, IRS<->ROI legs masked).

The result is the 80-dimensional condition feature (noiseless) of frame
0, compared against the vendored reference within 1e-4 relative error.

Run: ``python examples/zy_lwd_adapter.py`` (numpy only; no zy-lwd
dependency, no torch).
"""

from pathlib import Path

import numpy as np

from sionna_ris.backend.free_space import FreeSpaceBackend
from sionna_ris.geometry import free_space_channel
from sionna_ris.panel import PanelSpec

GOLDEN = Path(__file__).resolve().parent.parent / "tests" / "golden" / "zy_lwd_v1.npz"
WAVELENGTH = 0.01
AMPLITUDE = np.sqrt(0.1)
G_OLD = 8.2337  # 论文管线的发射信号尺度（见 _build_cond_cache.py）
GATE = 1e-4


def build_links(g):
    """Rebuild the pipeline's link matrices from module building blocks."""
    aps = g["aps"]                    # [12,3]
    roi = g["roi_centers"]            # [4096,3]
    els = g["irs_elements"]           # [32,3]
    half = len(els) // 2
    panels = [
        PanelSpec(center=g["panel_centers"][i], normal=[0, 1, 0],
                  positions=els[:half] if i == 0 else els[half:])
        for i in range(2)
    ]
    be = FreeSpaceBackend()

    # RIS 链路：两块面板的逐阵元积木拼成 [32,12] / [4096,32]
    a_r = np.concatenate([be.tx_to_elements(aps, p, WAVELENGTH,
                                            amplitude=AMPLITUDE)
                          for p in panels], axis=1).T            # [32,12]
    s_r = np.concatenate([be.elements_to_rx(roi, p, WAVELENGTH,
                                            amplitude=AMPLITUDE)
                          for p in panels], axis=0).T            # [4096,32]

    # 直连链路：ROI<->AP 自由空间（模块内核）+ vendor 掩码
    a_s_raw = free_space_channel(roi, aps, WAVELENGTH, amplitude=AMPLITUDE)
    a_s = a_s_raw * g["v_A_S"]                                    # [4096,12]
    s_a = a_s_raw * g["v_S_A"]                                    # [4096,12]

    return {
        "A_S": a_s, "S_A": s_a,
        "A_R": a_r, "R_A": a_r.T,
        "S_R": s_r * g["v_S_R"], "R_S": s_r * g["v_R_S"],
    }


def condition_feature(g, links, frame=0):
    """论文 (3-25) 的 80 维条件特征（无噪），帧号可指定。"""
    x = (np.ones((12, 1), dtype=np.complex128) / 4.0 * G_OLD)
    phi = g["phase_schedule"][frame]                             # [32]
    th = np.exp(1j * phi)                                        # [32]
    s = g["roi_occ"]                                             # [4096]

    # (4-6) 散射直连项
    h_sr = (links["A_S"].T * s[None, :]) @ links["S_A"]          # [12,12]
    # (4-8) 第一项：AP->IRS->ROI->AP
    m1 = (links["R_S"].T * s[None, :]) @ links["A_S"]            # [32,12]
    h_si1 = (links["R_A"] * th[None, :]) @ m1                    # [12,12]
    # (4-8) 第二项：AP->ROI->IRS->AP
    h_si2 = ((links["S_A"].T * s[None, :]) @ (links["R_S"] * th[None, :])) \
        @ links["A_R"]                                           # [12,12]
    h_s = h_sr + h_si1 + h_si2
    y = h_s @ x                                                  # [12,1]
    return np.concatenate([x.real.ravel(), x.imag.ravel(),
                           y.real.ravel(), y.imag.ravel(), phi])


def main():
    with np.load(GOLDEN) as z:
        g = {k: z[k] for k in z.files}
    links = build_links(g)
    cond = condition_feature(g, links, frame=0)
    ref = g["cond_feature"]
    abserr = np.abs(cond - ref)
    rel = abserr / (np.abs(ref) + 1e-30)
    print(f"[adapter] cond feature max rel err = {rel.max():.3e}, "
          f"max abs err = {abserr.max():.3e} (gate {GATE:.0e})")
    ok = rel.max() < GATE
    print("[adapter] " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
