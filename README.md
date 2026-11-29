# sionna-ris

RIS/IRS channel modeling for NVIDIA Sionna RT — per-element two-hop
channels, frame-level phase schedules, and a pluggable occlusion story.
Built for research on RIS-assisted sensing and communication; the first
application is the IRS-assisted point-cloud reconstruction pipeline.

RIS/IRS 信道建模模块，面向 NVIDIA Sionna RT：逐阵元两跳信道、帧级相位
调度、可插拔遮挡。第一个应用是 IRS 辅助点云重建管线。

## Why / 为什么要有这个模块

Sionna RT has no RIS support (verified against v2.2.0-dev: no RIS class,
no programmable phase screen). A RIS is not a mirror: each element
reradiates with its own programmable phase, so the honest model is a
per-element two-hop channel, not a specular bounce. This module computes
exactly that, with sionna contributing occlusion and non-RIS multipath.

Sionna RT 没有 RIS 支持（v2.2.0-dev 实测 0 命中）。RIS 不是镜子：每个
阵元以各自可编程的相位重新辐射，所以诚实的模型是逐阵元两跳信道，而不是
镜面反射。本模块就算这个；遮挡和非 RIS 多径交给 sionna。

## Architecture / 架构

```
PanelSpec ──┐
            ├─> per-element channels ──> RISChannel ── apply(schedule) ──> H(t)
PhaseSchedule┘        (h_tx [A,N], h_rx [N,B])                    [T,B,A]
                            │
                     occlusion provider
                  (external masks | ray_test)
```

- `PanelSpec`: rectangular layout (nx × ny, spacing) or explicit element
  positions; deterministic in-plane axes from the normal; optional
  per-element reradiation factor (vectorized callable over
  `(k_in, k_out)` direction pairs, isotropic by default).
- `PhaseSchedule`: `[T, N]` phase table (radians or complex); a plain
  sequence over configurations, so a future continuous-time source needs
  no kernel change.
- Kernel: passband `e^{+jkd}` convention, parameterized amplitude law,
  CIR with time zero at TX emission.
- Two backends: `FreeSpaceBackend` (pure numpy; occlusion from external
  masks or spherical occluders) and `SionnaRTBackend` (mitsuba
  `ray_test` occlusion plus non-RIS path extraction via PathSolver).
  Same geometry and amplitude law in both; the degenerate test pins them
  to each other.

## Quick start / 快速开始

```python
import numpy as np
from sionna_ris import PanelSpec, PhaseSchedule
from sionna_ris.backend import FreeSpaceBackend

panel = PanelSpec(center=[1.0, 2.0, 1.5], normal=[0, 1, 0],
                  layout=(4, 4, 0.1))          # 16 elements, 0.1 m pitch
aps = np.random.normal(size=(12, 3))           # 12 AP antennas
roi = np.random.normal(size=(4096, 3))         # 4096 ROI unit centers

backend = FreeSpaceBackend()
h_tx = backend.tx_to_elements(aps, panel, wavelength=0.01)
h_rx = backend.elements_to_rx(roi, panel, wavelength=0.01)

schedule = PhaseSchedule(np.zeros((8, 16)))    # 8 frames of 16 phases
H = backend.per_element_channels(aps, roi, panel, 0.01).apply(schedule)
# H[t, b, a]: end-to-end channel for configuration t
```

## Golden benchmark / 黄金基准

`tests/golden/zy_lwd_v1.npz` is a one-time extraction from the zy-lwd
reference pipeline (real phase schedule, real occlusion masks, real
scene). The golden tests compare the module against it within 1e-4
relative error (observed: 5.4e-08 on link matrices, 1.1e-05 on the full
80-dim condition feature). Reproduce with
`python tools/extract_golden.py` (needs the reference project; CI does
not). Provenance: `tests/golden/PROVENANCE.md`.

## Install / 安装

```bash
pip install -e .                 # core (numpy only)
pip install -e '.[sionna]'       # + sionna-rt backend (mitsuba, CUDA or LLVM)
pip install -e '.[test]'         # + pytest, pylint
```

## Tests / 测试

```bash
pytest tests/ -v          # 36 tests; sionna-only tests skip without the extra
pylint --rcfile=pylintrc src/   # 10.00/10
```

## Status / 状态

v1: per-element channels, frame-level schedules, two backends, golden
benchmark (including a non-zero-frame phase-sign check), boundary
convention conversion (`non_ris_paths(convention="module")`).

v1.1 (deferred, see the spec's v2.1 notes): mesh occluders (walls,
furniture) and the `build_scene` scene helper. v1 occludes against
spherical occluders or externally supplied masks; an application needing
wall occlusion implements the provider protocol (a ~20-line function).

Not in v1: phase optimization, RIS-RIS multi-bounce,
transmission-type RIS, mobility, continuous-time schedules (the seam
exists).

## License / 许可

Apache-2.0 (`LICENSE`). Commits are signed-off (DCO), matching the
NVlabs/sionna-rt contribution convention:
`git commit -s`.
