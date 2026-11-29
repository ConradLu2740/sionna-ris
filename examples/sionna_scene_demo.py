#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-ris contributors
# SPDX-License-Identifier: Apache-2.0
"""Sionna-rt scene chain: the minimal complete wiring of the module.

This is the first end-to-end example on the sionna path (the numpy-only
adapter is ``examples/zy_lwd_adapter.py``). It wires the whole chain in
one script:

1. ``build_scene`` creates the sionna-rt scene and adds one 4x4 RIS
   panel as an occluder -- geometry that rays must not cross, never a
   tracked reflection surface (module design D10);
2. the application adds its own TX and RX devices; walls, furniture and
   further devices are the application's job, not the module's;
3. ``SionnaRTBackend(scene)`` computes the per-element RIS channels,
   with occlusion from an explicit sphere list (the module's occluder
   protocol: the scene is not consulted for RIS-leg occlusion);
4. ``PhaseSchedule`` + ``RISChannel.apply`` compose the frame-level
   end-to-end channel ``H(t)``;
5. ``non_ris_paths`` extracts the components that do not go through the
   RIS (LOS and multipath), in the module's ``e^{+jkd}`` convention.

Applications build their own logic on top of this wiring.

Run: ``python examples/sionna_scene_demo.py`` (needs the sionna extra).
"""

import numpy as np

import sionna.rt

from sionna_ris import PhaseSchedule
from sionna_ris.backend import SionnaRTBackend
from sionna_ris.occlusion import Sphere
from sionna_ris.panel import PanelSpec
from sionna_ris.scene import build_scene

C = 299_792_458.0
WAVELENGTH = 0.01                       # lambda = 1 cm (30 GHz)
FREQUENCY = C / WAVELENGTH
SEED = 7


def main():
    # 1) 场景 + 面板遮挡体（build_scene 是薄封装：墙/家具/TX/RX 归应用）
    panel = PanelSpec(center=[0.0, 3.0, 1.5], normal=[0.0, 1.0, 0],
                      layout=(4, 4, 0.1))                 # 16 阵元
    scene = build_scene([panel], FREQUENCY)
    scene.tx_array = sionna.rt.PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
    scene.rx_array = sionna.rt.PlanarArray(num_rows=1, num_cols=1,
                                           pattern="iso", polarization="V")
    scene.add(sionna.rt.Transmitter("tx", position=[-2.0, 0.0, 1.5],
                                    power_dbm=0))
    scene.add(sionna.rt.Receiver("rx", position=[2.0, 6.0, 2.5]))
    print(f"[scene] frequency = {FREQUENCY:.6e} Hz, "
          f"objects = {sorted(scene.objects)}")

    tx = np.array([[-2.0, 0.0, 1.5]])                      # 1 发射点
    rx = np.array([[2.0, 6.0, 2.5]])                       # 1 接收点

    # 2) RIS 逐阵元信道：遮挡体是显式球列表（模块口径），不是场景内容
    occluders = [Sphere([0.0, 3.0, 1.5], 0.08)]            # 挡一部分 TX 腿
    backend = SionnaRTBackend(scene=scene)
    channel = backend.per_element_channels(tx, rx, panel, WAVELENGTH,
                                           occluders=occluders)
    blocked_tx = int(np.sum(channel.h_tx[0] == 0))
    blocked_rx = int(np.sum(channel.h_rx[:, 0] == 0))
    print(f"[ris] elements = {panel.num_elements}, "
          f"occluded legs: TX->el {blocked_tx}/{panel.num_elements}, "
          f"el->RX {blocked_rx}/{panel.num_elements}")

    # 3) 帧级相位调度 + apply：H(t) 形状 [T, B, A]
    rng = np.random.default_rng(SEED)
    frames = np.zeros((3, panel.num_elements))
    frames[1:] = rng.uniform(-np.pi, np.pi, size=(2, panel.num_elements))
    h_t = channel.apply(PhaseSchedule(frames))
    print(f"[ris] H(t) shape = {h_t.shape}  (T, B, A)")
    for t in range(h_t.shape[0]):
        print(f"[ris]   frame {t}: H = {h_t[t, 0, 0]:+.6f}   "
              f"|H| = {abs(h_t[t, 0, 0]):.6f}")

    # 4) 非 RIS 分量：sionna PathSolver 的 LOS/多径，转模块约定。
    # sionna 的 LOS 幅度是 Friis 形式 lambda/(4 pi d)（含天线有效口径），
    # 与模块内核的 1/d 差一个正的标定常数 lambda/(4 pi)——边界只转相位，
    # 幅度标定归应用（见 non_ris_paths 文档）。
    comp = backend.non_ris_paths("tx", "rx", convention="module")
    los = int(np.argmin(comp["tau"]))
    a_los = comp["a"][0, 0, los]
    d = float(np.linalg.norm(rx[0] - tx[0]))
    ref = WAVELENGTH / (4.0 * np.pi * d)
    print(f"[non-ris] LOS |a| = {abs(a_los):.6f} "
          f"(free-space lambda/(4 pi d) = {ref:.6f}, d = {d:.3f} m), "
          f"tau = {comp['tau'][los] * 1e9:.3f} ns")

    # 5) 链路自检：LOS 必须在（场景里 TX/RX 视线不穿面板）
    if comp["a"].size < 1:
        print("[non-ris] FAIL: no non-RIS path found")
        return 1
    print("[demo] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
