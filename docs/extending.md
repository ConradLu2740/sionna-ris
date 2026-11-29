# 二次开发指南（extending sionna-ris）

本模块的边界是一条清晰的内核/应用层切线：**内核算信道**（逐阵元两跳、
相位调度、CIR），**应用层做组合**（优化、聚合、追踪）。本文给出四个
扩展点，每个都配最小可跑示例；示例代码全部有测试覆盖，测试名随各节
注明，改示例前先改测试。

四个扩展点的共同形状：模块只定义协议与接缝，不注册、不继承、不改
内核——实现方按协议写一个类或函数，应用层直接使用。

## 1. Backend 协议（`src/sionna_ris/backend/base.py:16`）

`Backend` 是 `runtime_checkable` 的 `Protocol`，三个方法：

| 方法 | 签名要点 | 返回 | 语义 |
|---|---|---|---|
| `tx_to_elements` | `(tx_points, panel, wavelength, amplitude=1.0, exponent=1.0, occluders=None)` | `[A, N]` | TX 端点到每个阵元的信道腿 |
| `elements_to_rx` | `(rx_points, panel, wavelength, amplitude=1.0, exponent=1.0, occluders=None)` | `[N, B]` | 每个阵元到 RX 端点的信道腿 |
| `per_element_channels` | 同上加 `rx_points` | `RISChannel` | 两条腿合成一个结果对象（`h_tx` `[A,N]` + `h_rx` `[N,B]`） |

接入方式：自定义后端就是写一个满足这三个方法的类，**无需注册、
无需继承**——`Protocol` 按鸭子类型生效，应用层哪里要后端就在哪里
实例化。复用内核积木（`free_space_channel`、`RISChannel`）即可，
只换自己的幅度律或几何来源。下面是一个 1/d² 幅度律的最小后端：

```python
import numpy as np

from sionna_ris.channel import RISChannel
from sionna_ris.geometry import free_space_channel


class InverseSquareBackend:
    """Minimal custom backend: module kernel, 1/d^2 amplitude law."""

    def tx_to_elements(self, tx_points, panel, wavelength,
                       amplitude=1.0, exponent=1.0, occluders=None):
        return free_space_channel(tx_points, panel.element_positions,
                                  wavelength, amplitude=amplitude,
                                  exponent=2.0)          # the only change

    def elements_to_rx(self, rx_points, panel, wavelength,
                       amplitude=1.0, exponent=1.0, occluders=None):
        return free_space_channel(panel.element_positions, rx_points,
                                  wavelength, amplitude=amplitude,
                                  exponent=2.0)

    def per_element_channels(self, tx_points, rx_points, panel, wavelength,
                             amplitude=1.0, exponent=1.0, occluders=None):
        return RISChannel(self.tx_to_elements(tx_points, panel, wavelength),
                          self.elements_to_rx(rx_points, panel, wavelength),
                          wavelength,
                          tx_points=np.asarray(tx_points, dtype=np.float64),
                          element_points=panel.element_positions,
                          rx_points=np.asarray(rx_points, dtype=np.float64))
```

覆盖测试：`tests/test_phase_optimization.py::test_custom_backend_protocol`
（手算一条腿的 1/d²、`apply()` 端到端复算）。

## 2. OcclusionProvider 协议（`src/sionna_ris/occlusion.py:63`）

签名 `(from_pts, to_pts, occluders) -> mask`：`from_pts` 形如
`[A, 3]`、`to_pts` 形如 `[B, 3]`，返回 `[A, B]` 掩码，**1.0 开、
0.0 挡**。协议不规定判据——球判据（`mask_from_spheres`）只是两个
内置实现之一，应用可以按自己的场景几何写判据。

平面墙示例（无限大墙，按端点半空间位置判断腿是否穿墙，约 20 行）：

```python
import numpy as np


def make_wall_provider(y0):
    """Occlusion provider for an infinite wall in the plane y = y0.

    A leg is blocked when its endpoints fall in opposite open
    half-spaces (one strictly below y0, one at or above it); the wall
    itself belongs to the upper half-space. The wall position is closed
    over, so the occluders argument is unused.
    """

    def wall_provider(from_pts, to_pts, occluders):
        from_pts = np.asarray(from_pts, dtype=np.float64)
        to_pts = np.asarray(to_pts, dtype=np.float64)
        below_from = from_pts[:, 1] < y0                  # [A]
        below_to = to_pts[:, 1] < y0                      # [B]
        crossed = below_from[:, None] != below_to[None, :]    # [A, B]
        return (~crossed).astype(np.float64)

    return wall_provider
```

口径：腿被挡当且仅当两端点落在相反的开的半空间（一个严格在 y0 以下、
一个在 y0 或以上）；墙面自身归上半空间。

接入方式：后端的 `occluders` 参数吃 `Sphere` 序列、`Mesh` 序列
（v1.1 起，仅 `SionnaRTBackend`：墙/家具，mitsuba 可加载的 dict 或
文件路径）或 `ExternalMaskProvider`，**不直接吃 callable
provider**。自由空间后端仍只支持球与外部掩码（收到 `Mesh` 抛带
指引的 `ValueError`）。自定义
provider 由应用自己逐腿调用，再用 `ExternalMaskProvider` 包起来喂给
后端（tx 掩码 `[A, N]`、rx 掩码 `[N, B]`，注意 rx 腿的调用顺序是
(阵元, 端点) 才是 `[N, B]`）。下例中 `tx_points`/`rx_points`/`panel`
是应用自有变量：

```python
from sionna_ris.backend import FreeSpaceBackend
from sionna_ris.occlusion import ExternalMaskProvider

provider = make_wall_provider(y0=1.0)
masks = ExternalMaskProvider({
    "tx": provider(tx_points, panel.element_positions, None),   # [A, N]
    "rx": provider(panel.element_positions, rx_points, None),   # [N, B]
})
channel = FreeSpaceBackend().per_element_channels(
    tx_points, rx_points, panel, wavelength=0.01, occluders=masks)
```

覆盖测试：`tests/test_occlusion.py::test_plane_wall_provider_masks_crossing_legs`
（跨墙腿掩码 0、同侧 1，并经 `ExternalMaskProvider` 端到端把腿置零）。

## 3. element_factor：阵元辐射方向图（`src/sionna_ris/panel.py:26`）

`PanelSpec` 的 `element_factor` 是向量化回调 `(k_in, k_out) -> float`：
每条腿调用一次，收到形如 `[..., 3]` 的方向数组，返回可广播到腿形状
的因子。语义钉死：`k_in = (to - from)/d` 是**端点指向阵元**的入射
单位向量，`k_out = -k_in` 是再辐射方向。默认 `None` 为各向同性。

示例：按入射角衰减的余弦方向图（阵元对偏离法向入射的波辐射更弱）：

```python
import numpy as np

from sionna_ris import PanelSpec
from sionna_ris.backend import FreeSpaceBackend

PANEL_NORMAL = np.array([0.0, 1.0, 0.0])


def cosine_pattern(k_in, k_out):
    """Cosine element pattern: gain = cos of the incidence angle,
    clipped at zero for incidence from behind the panel."""
    cos_theta = np.clip(np.sum(k_in * PANEL_NORMAL, axis=-1), 0.0, 1.0)
    return cos_theta


panel = PanelSpec(center=[1.0, 2.0, 1.5], normal=[0, 1, 0],
                  layout=(4, 4, 0.1), element_factor=cosine_pattern)
h_tx = FreeSpaceBackend().tx_to_elements(
    np.array([[-3.5, 0.0, 0.0]]), panel, wavelength=0.01)  # 已含方向图
```

覆盖测试：`tests/test_phase_optimization.py::test_element_factor_cosine_pattern`
（与手算 `free_space_channel * cos(theta)` 逐项相等，且与各向同性面板
结果不同）。

## 4. PhaseSchedule 接缝：连续时间相位源（`src/sionna_ris/phase.py:8`）

`PhaseSchedule` 刻意只是一个「配置序列」：内核（`RISChannel.apply`）
只消费 `as_complex()`、`__len__`、`__getitem__`、`num_elements` 四个
成员，「帧」不在内核词汇表里。连续时间相位源实现同一接口即可接入，
内核零改动：

```python
import numpy as np


class RampSchedule:
    """Continuous-time phase source: element n sweeps 2*pi*n*t/period.

    Implements the PhaseSchedule interface (as_complex, __len__,
    __getitem__, num_elements); RISChannel.apply consumes it unchanged.
    """

    def __init__(self, num_elements, period, num_steps):
        self._elements = int(num_elements)
        self._period = float(period)
        self._times = np.linspace(0.0, period, num_steps, endpoint=False)

    def as_complex(self):
        n = np.arange(self._elements)
        return np.exp(2j * np.pi * np.outer(self._times, n) / self._period)

    def __len__(self):
        return len(self._times)

    def __getitem__(self, index):
        n = np.arange(self._elements)
        return np.exp(2j * np.pi * self._times[index] * n / self._period)

    @property
    def num_elements(self):
        return self._elements
```

覆盖测试：`tests/test_phase_optimization.py::test_continuous_time_phase_source`
（`apply()` 直接吃该对象，结果与同一张 `[T, N]` 表构造的
`PhaseSchedule` 完全一致）。

## 5. 应用层组合：h_tx / h_rx 是积木，apply() 只是一种聚合

`RISChannel` 暴露的 `h_tx` `[A,N]` 与 `h_rx` `[N,B]` 就是积木；
`apply(schedule)` 只是把它们按 `sum_n h_rx[n,b] * Phi[t,n] * h_tx[a,n]`
聚合成端到端 `H(t)` 的一种方式。论文式 (4-8) 的四跳组合
（`H_SI1` / `H_SI2`）不经过 `apply()`，直接对积木做矩阵乘法，见
`examples/zy_lwd_adapter.py:82-88`：那里用 `R_S`、`A_S`、`R_A` 等
积木矩阵拼出两条 RIS 高阶链路，与 `apply()` 无关——聚合方式由应用
决定，模块不预设。

**动态目标追踪模式**：目标每动一帧，就重算一次
`per_element_channels`（新几何）并换一个 `PhaseSchedule`（新调度），
两者互不缓存、互不依赖。内核（`RISChannel`、`free_space_channel`、
`PhaseSchedule`）无状态无缓存，每次调用都是纯函数，逐帧重算直接
支持，不需要 invalidate 任何东西。参考 `examples/phase_optimization.py`
对第二个目标点的做法：另建一个 channel 即可。

## 6. 不要扩展的

- **复数约定 e^{+jkd}（D13）**：内核 passband 相位符号、CIR 时间零点
  取 TX 发射时刻、抽头时延全为正，由黄金基准钉死；sionna 值在边界
  转换（`non_ris_paths(convention="module")`）。应用层不要在自己的
  代码里翻相位符号，只消费模块输出。
- **黄金基准容差 1e-4**：`tests/golden/` 对拍的相对误差上界是裁决
  口径（D12），不是可调参数；调容差让测试变绿等同于破坏基准。

这两项动了，等于换了一个模块。

## 7. 已知边界（v1.1 之后仍 deferred）

- **遮挡判据的端点落球内差异**：球判据是「球心到线段的距离
  < 半径」（投影 clamp 到线段端点），而参考实现（zy-lwd
  `occlusion.py`）要求投影严格位于线段内部且端点自身不算遮挡体。
  当端点本身落在球内时，两者结论相反（模块判挡、参考判开）。黄金
  场景不触发此差异（对拍见 `tests/test_zy_lwd_adapter.py`）；自建
  球遮挡体时注意这一条。
- **ray_test 批量分支的覆盖**：`RayTestProvider` 的批量射线分支只在
  mitsuba 包变体（cuda/llvm AD，即 drjit packet 模式）下跑到；scalar
  变体走逐条循环（`src/sionna_ris/backend/sionna_rt.py:104`）。无
  GPU 的 CI 上批量分支不被执行。
- **free_space_channel 的显存/内存形状**：内核物化 `[A, B, 3]` 的
  差值张量（`src/sionna_ris/geometry.py:47`）。4096×12 量级无感；
  超大端点集（十万级）请自分块调用，再拼结果。
