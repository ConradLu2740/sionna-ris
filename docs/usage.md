# 使用文档（usage）

> sionna-ris v0.2.0。安装、上手、常见任务、注意事项与 API 速查。
> 二次开发（自定义后端、遮挡 provider、阵元方向图、连续时间相位源）见
> [extending.md](extending.md)；设计动机与架构见 README。

## 这个模块给你什么

1. **逐阵元两跳 RIS 信道**。TX 到每个阵元、每个阵元到 RX，模块自己算几何与
   幅度律，输出积木 `h_tx [A, N]` 与 `h_rx [N, B]`。阵元级精度，近场正确，
   不要求远场近似。
2. **帧级相位调度**。相位表 `[T, N]` 随意更换，几何只算一次；连续时间相位源
   实现同一接口即可接入，内核不动。
3. **两个后端与黄金基准**。`FreeSpaceBackend` 纯 numpy（球遮挡体或外部掩码）；
   `SionnaRTBackend` 用 mitsuba 光线追踪判定遮挡（球 + mesh 墙），并抽取非
   RIS 多径分量。模块输出与论文参考管线对拍：链路矩阵相对误差 5.4e-08，
   80 维条件特征 1.1e-05（门 1e-4）。

## 安装

```bash
pip install -e .                 # 核心：只依赖 numpy
pip install -e '.[sionna]'       # sionna-rt 后端：mitsuba + sionna-rt（CUDA 或 LLVM）
pip install -e '.[test]'         # 测试工具：pytest + pylint
```

Python 3.11+。sionna 后端需要可用的 drjit 后端（CUDA GPU 或 LLVM）；没装也能
用核心，相关测试自动跳过。

## 5 分钟上手

```python
import numpy as np
from sionna_ris import PanelSpec, PhaseSchedule
from sionna_ris.backend import FreeSpaceBackend

panel = PanelSpec(center=[1.0, 2.0, 1.5], normal=[0, 1, 0],
                  layout=(4, 4, 0.1))        # 16 个阵元，间距 0.1 m
aps = np.random.default_rng(0).normal(size=(12, 3))   # 12 个 AP 天线
roi = np.random.default_rng(1).normal(size=(4096, 3)) # 4096 个目标点

backend = FreeSpaceBackend()
channel = backend.per_element_channels(aps, roi, panel, 0.01)
schedule = PhaseSchedule(np.zeros((8, 16)))  # 8 帧，每帧 16 个相位（弧度）
H = channel.apply(schedule)
print(H.shape)                               # (8, 4096, 12) = (T, B, A)
```

`H[t, b, a]` 是第 `t` 个相位配置下 AP `a` 到目标点 `b` 的端到端信道。几何只算
一次，换相位表不重算几何：

```python
rng = np.random.default_rng(7)
new_schedule = PhaseSchedule(rng.uniform(-np.pi, np.pi, size=(8, 16)))
H2 = channel.apply(new_schedule)            # 同一 channel，零几何重算
print(np.abs(H2 - H).max())                 # 相位换了，H 随之改变
```

## 核心概念

| 概念 | 一句话 |
|---|---|
| `PanelSpec` | 一块面板：中心 + 法向 + 排布（或显式阵元位置），可选阵元方向图 |
| `PhaseSchedule` | `[T, N]` 相位表，弧度（实数）或复数因子 |
| `RISChannel` | 一对积木 `h_tx [A, N]` / `h_rx [N, B]`，加 `apply` / `cir` |
| `apply` | `H[t, b, a] = Σ_n h_rx[n, b] · Φ[t, n] · h_tx[a, n]` |
| `occluders` | `Sphere` 序列、`ExternalMaskProvider` 或 `Mesh`（仅 sionna 后端） |

「几何追一次、相位调度随便换」是整个模块的结构：`per_element_channels` 只依
赖几何，`apply` 只依赖相位表，两者互不缓存。

## 常见任务

### 任务 1：只要积木，自己组合

`apply` 只是一种聚合。要拼高阶路径（如论文的四跳项），直接拿积木做矩阵乘：

```python
h_tx, h_rx = channel.h_tx, channel.h_rx   # [A, N] / [N, B]
print(h_tx.shape, h_rx.shape)             # (12, 16) (16, 4096)
single = np.einsum("nb,tn,an->tba", h_rx,
                   schedule.as_complex(), h_tx)   # 与 apply 等价
print(np.abs(single - H).max())                  # 0.0
```

### 任务 2：遮挡

球遮挡体（点到线段距离判据）：

```python
from sionna_ris import Sphere

occluders = [Sphere(center=[0.5, 1.0, 0.75], radius=1.2)]  # 挡在 AP 与面板之间
ch_occ = backend.per_element_channels(aps, roi, panel, 0.01,
                                      occluders=occluders)
blocked = (ch_occ.h_tx == 0).sum()       # 被挡死的 TX 腿数（共 12 x 16 = 192 条）
print("blocked TX legs:", blocked)
```

自己的遮挡引擎（游戏引擎、另一套射线追踪、解析式）：算好掩码喂进来。tx 掩码
`[A, N]`，rx 掩码 `[N, B]`，1.0 开、0.0 挡：

```python
from sionna_ris import ExternalMaskProvider

tx_mask = np.ones((12, 16))
tx_mask[:, :4] = 0.0                        # 前 4 个阵元的 TX 腿全挡
rx_mask = np.ones((16, 4096))
masks = ExternalMaskProvider({"tx": tx_mask, "rx": rx_mask})
ch_ext = backend.per_element_channels(aps, roi, panel, 0.01,
                                      occluders=masks)
print((ch_ext.h_tx == 0).sum())             # 48 = 12 AP x 4 阵元
```

墙和家具（mesh 遮挡体，仅 sionna 后端，mitsuba 可加载的 dict 或文件路径）：

```python
import mitsuba as mi
from sionna_ris import Mesh, build_scene
from sionna_ris.backend import SionnaRTBackend

scene = build_scene([panel], frequency=2.9979e10)   # 面板作为遮挡体入场景
wall = Mesh({                                        # 一堵 y=0.5 的薄墙
    "type": "cube",
    "to_world": mi.ScalarTransform4f.translate([0.0, 0.5, 1.5])
                @ mi.ScalarTransform4f.scale([2.0, 0.05, 1.5]),
})
be_rt = SionnaRTBackend(scene)
tx1 = np.array([[-3.5, 4.0, 0.0]])
rx_front = np.array([[2.0, 1.25, 0.0]])     # 墙前
rx_behind = np.array([[2.0, -0.25, 0.0]])   # 墙后
for name, rx in [("front", rx_front), ("behind", rx_behind)]:
    ch = be_rt.per_element_channels(tx1, rx, panel, 0.01, occluders=[wall])
    H1 = ch.apply(PhaseSchedule(np.zeros((1, 16))))
    print(name, "|H| =", round(abs(H1[0, 0, 0]), 6))
# front |H| = 0.312867 / behind |H| = 0.0（16 条腿全被墙挡死）
```

### 任务 3：相位调度

帧级弧度表、复数因子、连续时间源都走 `PhaseSchedule` 接口；接自己的优化器
时，把优化出的相位包成表喂给 `apply`。共轭匹配（连续最优）最小示例：

```python
def conjugate_gain(ch):
    """对单 TX 单 RX 做共轭匹配，返回 (零相位|H|, 共轭|H|)。"""
    n = ch.h_tx.shape[1]
    zero = ch.apply(PhaseSchedule(np.zeros((1, n))))[0, 0, 0]
    phase = -np.angle(ch.h_tx[0] * ch.h_rx[:, 0])
    conj = ch.apply(PhaseSchedule(phase[None, :]))[0, 0, 0]
    return abs(zero), abs(conj)

z, c = conjugate_gain(channel)
print(f"zero {z:.6f} -> conjugate {c:.6f} ({20 * np.log10(c / z):+.2f} dB)")
```

四种相位策略的完整对比（零相位/随机/共轭/2-bit 量化）见
`examples/phase_optimization.py`，数字已钉成回归测试。

### 任务 4：CIR 与非 RIS 分量

`cir()` 返回相位无关的抽头（时延 + 幅度）；施加相位后的 CIR 自己乘 `Φ[t, n]`：

```python
delays, amps = channel.cir()                # 各 [A, B, N]，时延零点 = TX 发射
phi = schedule.as_complex()                 # [T, N]
taps = amps[None, :, :, :] * phi[:, None, None, :]   # [T, A, B, N]
print(delays.shape, taps.shape)
```

非 RIS 分量（LOS 与多径）从 sionna 场景抽，`convention="module"` 在边界转成
模块的 `e^{+jkd}` 约定，可直接与模块输出相加：

```python
import sionna.rt
from sionna.rt import Receiver, Transmitter

scene.tx_array = sionna.rt.PlanarArray(num_rows=1, num_cols=1,
                                       pattern="iso", polarization="V")
scene.rx_array = sionna.rt.PlanarArray(num_rows=1, num_cols=1,
                                       pattern="iso", polarization="V")
scene.add(Transmitter("tx", position=[-3.5, 4.0, 0.0], power_dbm=0))
scene.add(Receiver("rx", position=[2.0, 1.25, 0.0]))
paths = be_rt.non_ris_paths("tx", "rx", convention="module")
print(paths["a"].shape, paths["tau"].shape)  # (1, 1, paths) (paths,)
```

场景里的完整接线（面板入场景、球遮挡、apply、非 RIS 分量）见
`examples/sionna_scene_demo.py`。

### 任务 5：动态目标追踪

目标每动一帧，重算一次信道并换一个相位表。内核无状态无缓存，逐帧重算直接
成立：

```python
frames = [np.array([[2.0, 1.25, 0.0]]),      # 墙前
          np.array([[2.0, -0.25, 0.0]])]     # 墙后
for t, rx in enumerate(frames):
    ch = be_rt.per_element_channels(tx1, rx, panel, 0.01, occluders=[wall])
    z, c = conjugate_gain(ch)
    print(f"frame {t}: zero |H|={z:.6f}, conjugate |H|={c:.6f}")
# frame 0: 0.312867 / 1.593034；frame 1: 0.0 / 0.0（完全遮挡）
```

### 任务 6：自定义

自定义后端、遮挡 provider、阵元方向图、连续时间相位源，四个接缝各带最小示例
与测试，见 [extending.md](extending.md)。

### 任务 7：把 RIS 信道与非 RIS 路径合并到一个物理口径

模块内核 `free_space_channel` 的幅度律是 `1/d`；sionna 的 LOS 幅度是 Friis
形式 `λ/(4πd)`（iso 方向图、单位增益）。两者**每跳**差一个正实标定常数
`K = λ/(4π)`，合并时按各自的跳数分别标定：

- LOS 是一跳：`non_ris_paths` 返回的 `a` 除以 `K` 就回到模块口径，与
  `free_space_channel(tx, rx, λ)` 相等（幅度 `1/d`、相位 `e^{+jkd}`）；
- RIS 是两跳：`apply` 输出的 `H` 保持模块口径；要折算到 Friis 口径就乘 `K²`
  （λ=0.01 m 时 `K≈7.96e-4`，每跳约 62 dB，两跳约 124 dB）。

```python
C = 299_792_458.0
lam = 0.01                                # 场景频率严格取 c/λ，标定常数才对得上
scene = sionna.rt.Scene()                 # 场景只供非 RIS 分量；RIS 腿由模块自己算
scene.frequency = C / lam
scene.tx_array = sionna.rt.PlanarArray(num_rows=1, num_cols=1,
                                       pattern="iso", polarization="V")
scene.rx_array = sionna.rt.PlanarArray(num_rows=1, num_cols=1,
                                       pattern="iso", polarization="V")
scene.add(Transmitter("tx", position=[-3.5, 4.0, 0.0], power_dbm=0))
scene.add(Receiver("rx", position=[2.0, 1.25, 0.0]))
be = SionnaRTBackend(scene=scene)

K = lam / (4.0 * np.pi)                   # 每跳标定常数（正实数）
comp = be.non_ris_paths("tx", "rx", convention="module")
a_los = comp["a"][0, 0, int(np.argmin(comp["tau"]))]   # LOS 分量：一跳
ch = be.per_element_channels(tx1, rx_front, panel, lam)   # RIS：两跳，模块口径
H = ch.apply(PhaseSchedule(np.zeros((1, panel.num_elements))))[0, 0, 0]
print(f"|a| = {abs(a_los):.3e} -> |a|/K = {abs(a_los / K):.6f}")
print(f"|H_ris| = {abs(H):.6f} -> |H_total| = {abs(H + a_los / K):.6f}")
print(f"Friis 口径：|LOS| = {abs(a_los):.3e}，|RIS| = {abs(K ** 2 * H):.3e}")
# |a| = 1.294e-04 -> |a|/K = 0.162623
# |H_ris| = 0.312867 -> |H_total| = 0.212154
# Friis 口径：|LOS| = 1.294e-04，|RIS| = 1.981e-07
```

合并是复数相加：上例里 LOS 与 RIS 项相位相差约 141°，`|H_total|` 比
`|H_ris|` 还小——相消是真实的物理效应，把该拿的拿回来正是相位优化（任务 3）
要解决的问题。Friis 口径下 LOS 比 RIS 两跳高约 650 倍；模块口径下两者同量级，
因为 `1/d` 律把两跳的衰减算进了乘积。

阵元方向图走在同一条标定链上。把阵元建模为有方向图的再辐射体，通过
`PanelSpec(element_factor=...)` 接入，每条腿乘一次方向图因子；带方向图的
两跳（Friis 口径）= `K²·Σ_n f(tx→n)·Φ_n·f(n→rx)·h_tx[n]·h_rx[n]`：

```python
PANEL_NORMAL = np.array([0.0, 1.0, 0.0])

def double_sided_cosine(k_in, k_out):
    """双面余弦方向图：阵元前后都再辐射，偏离法向按 |cos| 衰减。"""
    return np.abs(np.sum(k_in * PANEL_NORMAL, axis=-1))

panel_pat = PanelSpec(center=[1.0, 2.0, 1.5], normal=[0, 1, 0],
                      layout=(4, 4, 0.1), element_factor=double_sided_cosine)
h_tx_iso = be.tx_to_elements(tx1, panel, lam)          # 各向同性
h_tx_pat = be.tx_to_elements(tx1, panel_pat, lam)      # 已含方向图
print(f"|h_tx| 各向同性 {np.abs(h_tx_iso).sum():.6f} -> "
      f"双面余弦 {np.abs(h_tx_pat).sum():.6f}")
print(f"Friis 口径每腿 = K × 模块腿：{K * np.abs(h_tx_pat).sum():.3e}")
# |h_tx| 各向同性 3.108516 -> 双面余弦 1.208342
# Friis 口径每腿 = K × 模块腿：9.616e-04

# 端到端：方向图同时作用在两条腿上，两跳 = Σ_n h_tx[n]·Φ_n·h_rx[n]
# （h_tx/h_rx 已各自含方向图因子，Φ=1 零相位）
ch_iso = be.per_element_channels(tx1, rx_front, panel, lam)
ch_pat = be.per_element_channels(tx1, rx_front, panel_pat, lam)
H_iso = ch_iso.apply(PhaseSchedule(np.zeros((1, 16))))[0, 0, 0]
H_pat = ch_pat.apply(PhaseSchedule(np.zeros((1, 16))))[0, 0, 0]
print(f"|H| 各向同性 {abs(H_iso):.6f} -> 双面余弦 {abs(H_pat):.6f} "
      f"({20 * np.log10(abs(H_pat) / abs(H_iso)):+.2f} dB)")
print(f"Friis 口径两跳 = K² × 模块两跳：{K ** 2 * abs(H_pat):.3e}")
# |H| 各向同性 0.312867 -> 双面余弦 0.045615（-16.73 dB）
# Friis 口径两跳 = K² × 模块两跳：2.889e-08
```

端点在法向两侧时（上例 rx 在面板背后），extending.md 第 3 节的单面余弦
（背面入射裁零）会把一条腿清零；双面余弦对两侧入射都按 `|cos|` 衰减，两条腿
都活。端到端 0.312867 → 0.045615（-16.73 dB）：方向图在收发两侧各衰减一次，
比单看 tx 腿的 3.108516 → 1.208342 更狠，这就是两跳链路里方向图要按两条腿
连乘的原因。方向图的具体形状（旁瓣、单元间耦合）由应用层自己的回调决定，
模块只提供接入点。

## 注意事项

- **非 RIS 多径要显式加采样**：`non_ris_paths` 默认 `samples_per_src=1`，
  每个源方向只采一条，LOS 必然被追踪到，镜面反射与多径却通常会漏；要统计
  这些分量需 `samples_per_src >= 1e5`（参数直接透传 sionna PathSolver）。
- 复数约定 `e^{+jkd}` 由黄金基准钉死，应用层不要翻相位符号；sionna 的值先过
  `non_ris_paths(convention="module")` 边界转换再与模块输出相加。
- `cir()` 的抽头不含相位调度，施加相位后的 CIR 由用户乘 `Φ[t, n]`。
- `Mesh` 只在 sionna 后端可用；自由空间后端喂 `Mesh` 会抛错并指向
  `SionnaRTBackend` 或 `ExternalMaskProvider`。
- 面板进 sionna 场景只当遮挡体，不当被追踪的反射面；模块的遮挡判定走显式
  `occluders` 参数，与场景里有什么物体无关。
- 两端点距离小于 1e-9 m 会抛 `ValueError`（自由空间定律在该处奇异）。
- 掩码形状与端点/阵元数不符会抛 `ValueError`，不会静默置零。
- 球遮挡判据是「球心到线段距离 < 半径」；端点本身落在球内时与「点到直线 +
  投影在内」的口径结论不同，自建球遮挡体时知道这一条即可。

## API 速查

公开导出：`from sionna_ris import PanelSpec, PhaseSchedule, RISChannel,
free_space_channel, FreeSpaceBackend, SionnaRTBackend, Sphere, Mesh,
ExternalMaskProvider, mask_from_spheres, add_ris_panel, add_sphere_occluder,
build_scene`

| 入口 | 签名要点 | 返回 |
|---|---|---|
| `PanelSpec(center, normal, layout= 或 positions=, element_factor=None)` | 排布 `(nx, ny, spacing)` 或显式 `[N, 3]` | 面板几何 |
| `PanelSpec.element_positions` | 属性，阵元坐标 | `[N, 3]` |
| `PanelSpec.num_elements` | 属性，阵元数 | `int`（N） |
| `PanelSpec.in_plane_axes` | 属性，面内轴对 | 两个 `[3]`（nx / ny 方向） |
| `PhaseSchedule(phases)` | `[T, N]` 弧度或复数 | 相位配置序列 |
| `free_space_channel(from_pts, to_pts, wavelength, amplitude=1.0, exponent=1.0)` | `e^{+jkd}` 幅度律 | `[A, B]` |
| `Backend.tx_to_elements(tx_points, panel, wavelength, ..., occluders=None)` | 幅度律参数可调 | `[A, N]` |
| `Backend.elements_to_rx(rx_points, panel, wavelength, ..., occluders=None)` | 同上 | `[N, B]` |
| `Backend.per_element_channels(tx_points, rx_points, panel, wavelength, ...)` | 两条腿一把 | `RISChannel` |
| `RISChannel.apply(schedule)` | `N` 须与阵元数一致 | `[T, B, A]` |
| `RISChannel.cir()` | 需构造时带三个点集 | `(delays, amps)` 各 `[A, B, N]` |
| `Sphere(center, radius)` / `Mesh(source)` / `ExternalMaskProvider({"tx", "rx"})` | 遮挡体三形态 | 遮挡输入 |
| `add_ris_panel(scene, panel, name="ris", thickness=0.01)` | 面板作遮挡体入场景 | `SceneObject` |
| `add_sphere_occluder(scene, sphere, name="sphere")` | 球遮挡体入场景 | `SceneObject` |
| `build_scene(panels, frequency)` | 建场景 + 设频率 + 加面板 | sionna-rt `Scene` |
| `SionnaRTBackend(scene).non_ris_paths(tx_name, rx_name, convention="module")` | 非 RIS 分量 | `{"a", "tau", "doppler"}` |

## 示例与验证

| 文件 | 内容 | 关键数字 |
|---|---|---|
| `examples/zy_lwd_adapter.py` | 论文管线换源 | 80 维条件 rel 1.1e-05 |
| `examples/phase_optimization.py` | 四种相位策略对比 | 共轭 +14.14 dB，2-bit 代价 0.79 dB |
| `examples/sionna_scene_demo.py` | sionna 场景端到端 | LOS 时延 24.284 ns = 7.28 m / c |

黄金基准：`tests/golden/`（夹具 + `PROVENANCE.md` 的 sha256）。本地验证：

```bash
pytest tests/ -v                  # 89 个测试
pylint --rcfile=pylintrc src/     # 10.00/10
```
