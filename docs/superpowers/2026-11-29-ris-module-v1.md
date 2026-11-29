# RIS/IRS 模块 v1 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建 `sionna-ris` repo，实现通用 RIS 信道模块 v1：逐阵元两跳信道 + 帧级相位调度 + 两个后端（自由空间 / sionna-rt），黄金基准复现 zy-lwd 解析结果。

**Architecture:** 纯 Python 包，核心内核（PanelSpec / PhaseSchedule / 逐阵元几何 / 信道组合 / CIR）零场景常数、零重依赖（numpy）；sionna-rt 只出现在一个后端文件里，作为可选 extra。TDD：每个任务先写失败测试。

**Tech Stack:** Python 3.11.9、numpy、pytest、pylint；可选依赖 sionna-rt 2.x + mitsuba（仅 SionnaRTBackend 与其测试需要）。

**Spec:** `C:\ai-workspace\kimi\github-6G\docs\superpowers\specs\2026-11-29-ris-module-design.md`（先读 spec 再实施；计划与 spec 冲突时以 spec 为准并回头修订计划）。

## Global Constraints

以下每条对本计划所有任务生效，逐字取自 spec：

- repo 位置 `C:\ai-workspace\kimi\sionna-ris`，包名 `sionna_ris`；Apache-2.0，每个 `.py` 文件顶部带 SPDX 头（`SPDX-License-Identifier: Apache-2.0`）。
- 所有 commit 带 DCO sign-off（`git commit -s`），与 NVlabs/sionna-rt 的 dco-check 要求一致。
- 内核零场景常数：32、224、80、0.01、`sqrt(0.1)` 只能出现在测试夹具和 example 里。
- 复数约定：内核 passband `e^{+jkd}`；CIR 时间零点 = TX 发射时刻，抽头时延全为正；变换约定 `H(f) = Σ a_p e^{+j2πfτ_p}`、重建 IFT 取 `e^{+j2πft}` 符号，写入 `channel.py` 模块文档字符串。
- 幅度契约：RIS 信道用模块自己的参数化幅度律（默认 `amplitude/d**exponent`，默认 `amplitude=1.0, exponent=1.0`）；`paths.a` 只在非 RIS 分量消费。
- 遮挡：provider 按腿调用 `(from_points, to_points, occluders) -> mask`；遮挡体集显式由应用给，不是「场景里有什么挡什么」；黄金夹具遮挡体 = 占据体素中心 + 半径 0.05 的球（与 `occlusion.py` 判据逐点等价）；面板与墙默认不进遮挡体集。
- 黄金测试口径：掩码按 `signal_y_batch`（AP 到 IRS 链路不乘遮挡掩码）；对拍链路矩阵层 + `H_s` `[12,12]` 层；相对误差硬门 1e-4，测试输出记录实际误差。
- 黄金夹具数据全部 vendor 进 repo，CI 不依赖 `C:\ai-workspace\qoder\zy-lwd`。
- pylint（自建 pylintrc）src/ 达到 10.00/10；`pytest` 全绿才许提交合并。
- 端点与阵元距离 < 1e-9 m 时抛 `ValueError`，不许静默 inf。

## Review Focus

spec 暗示但没有任务测试天然会覆盖、最可能咬使用者的五类输入，每类绑定到属管任务的测试：

1. **非轴对齐面板**（法向不沿坐标轴、带旋转）：阵元位置推导与端到端信道不能只对手阵面板成立。→ Task 2 加旋转面板位置测试；Task 7 加旋转面板端到端测试。
2. **端点与阵元重合或极近**（d→0）：幅度律爆炸。→ Task 4 加 `ValueError` 测试（Global Constraints 已钉行为）。
3. **相位表与面板阵元数不一致**（N 对不上、T=0）：必须明确报错，不许广播出错。→ Task 3 加形状校验测试。
4. **复数约定混用**（应用按 `e^{-jkd}` 喂入）：幅度查不出来，共轭相反。→ Task 5 加符号钉死测试（已知距离的相位值）+ CIR 约定测试。
5. **掩码形状不匹配**（per 端点×阵元 vs 广播规则）：静默广播算出错信道。→ Task 6 加形状不匹配抛错测试。

## File Structure

```
sionna-ris/
├── pyproject.toml            # 包元数据 + extras: sionna
├── pylintrc
├── LICENSE                   # Apache-2.0
├── README.md                 # 英中双语
├── src/sionna_ris/
│   ├── __init__.py           # 公开 API 再导出
│   ├── py.typed
│   ├── panel.py              # PanelSpec：排布参数或显式位置 -> element_positions [N,3]
│   ├── phase.py              # PhaseSchedule：[T,N] 弧度或复数；序列抽象
│   ├── geometry.py           # free_space_channel：参数化幅度律 + e^{+jkd}
│   ├── channel.py            # RISChannel：h_tx/h_rx + apply(schedule) -> H(t) + cir()
│   ├── occlusion.py          # Occluder 协议 + ExternalMaskProvider + Sphere
│   ├── backend/
│   │   ├── __init__.py
│   │   ├── base.py           # Backend 协议
│   │   ├── free_space.py     # FreeSpaceBackend（纯 numpy）
│   │   └── sionna_rt.py      # SionnaRTBackend + RayTestProvider + 非 RIS 分量
├── tests/
│   ├── conftest.py
│   ├── test_panel.py
│   ├── test_phase.py
│   ├── test_geometry.py
│   ├── test_channel.py
│   ├── test_occlusion.py
│   ├── test_free_space_backend.py
│   ├── test_sionna_backend.py
│   └── golden/
│       ├── zy_lwd_v1.npz     # vendor 的场景 + 期望值（Task 8 生成）
│       └── test_golden.py
├── tools/
│   └── extract_golden.py     # 对 zy-lwd 跑一次生成 npz（不在 CI 跑）
├── examples/
│   └── zy_lwd_adapter.py     # 80 维条件换源 smoke
└── docs/
    └── superpowers/          # spec 与 plan 随 repo 落这里
```

接口骨架（后续任务逐层实现，签名以此为准）：

```python
# panel.py
class PanelSpec:
    def __init__(self, center, normal, layout=None, positions=None,
                 element_factor=None): ...
    @property
    def element_positions(self) -> np.ndarray      # [N,3]
    @property
    def num_elements(self) -> int

# phase.py
class PhaseSchedule:
    def __init__(self, phases: np.ndarray): ...    # [T,N]
    def as_complex(self) -> np.ndarray             # [T,N]
    def __len__(self) -> int                       # T
    @property
    def num_elements(self) -> int                  # N

# geometry.py
def free_space_channel(from_pts: np.ndarray, to_pts: np.ndarray,
                       wavelength: float, amplitude: float = 1.0,
                       exponent: float = 1.0) -> np.ndarray   # [A,B] complex

# channel.py
class RISChannel:
    h_tx: np.ndarray      # [A,N]
    h_rx: np.ndarray      # [N,B]
    def apply(self, schedule: PhaseSchedule) -> np.ndarray     # [T,B,A]
    def cir(self) -> tuple[np.ndarray, np.ndarray]             # (delays [..], amps [..])

# occlusion.py
class Sphere:  # center [3], radius
    ...
def mask_from_spheres(from_pts, to_pts, spheres) -> np.ndarray  # [A,B] 0/1
class ExternalMaskProvider:
    def __init__(self, masks: dict[str, np.ndarray]): ...       # {"tx": [A,N], "rx": [N,B]}

# backend/base.py
class Backend(Protocol):
    def tx_to_elements(self, tx_points, panel, wavelength,
                       amplitude=1.0, exponent=1.0,
                       occluders=None) -> np.ndarray: ...        # [A,N]
    def elements_to_rx(self, rx_points, panel, wavelength,
                       amplitude=1.0, exponent=1.0,
                       occluders=None) -> np.ndarray: ...        # [N,B]
    def per_element_channels(self, tx_points, rx_points, panel, wavelength,
                             amplitude=1.0, exponent=1.0,
                             occluders=None) -> RISChannel: ...  # 上面两个的便捷组合
```

（应用拼高阶路径用 `tx_to_elements` / `elements_to_rx` 两个积木；`per_element_channels` 只是「TX 经 RIS 到 RX」单跳的便捷聚合。）

---

### Task 1: Repo 脚手架与包骨架

**Files:**
- Create: `pyproject.toml`、`pylintrc`、`LICENSE`、`README.md`（占位）、`src/sionna_ris/__init__.py`、`src/sionna_ris/py.typed`、`tests/conftest.py`、`docs/superpowers/`（spec 与 plan 拷入）

**Interfaces:**
- Consumes: 无
- Produces: 可 `pip install -e .` 的包；`sionna_ris.__version__`

- [ ] **Step 1: 建 repo 与 git 初始化**

```bash
mkdir -p /c/ai-workspace/kimi/sionna-ris && cd /c/ai-workspace/kimi/sionna-ris
git init -b main
```

- [ ] **Step 2: 写 `pyproject.toml`**

name=`sionna-ris`，version `0.1.0`，license Apache-2.0，requires-python `>=3.11`，dependencies 只列 `numpy`；extras `sionna = ["sionna-rt>=2.0"]`、`test = ["pytest", "pylint"]`；setuptools src 布局。

- [ ] **Step 3: 写 SPDX 头模板与 `__init__.py`**

`__init__.py` 顶部 SPDX 头，导出 `__version__ = "0.1.0"`。

- [ ] **Step 4: 写失败测试**

`tests/test_package.py`：`import sionna_ris; assert sionna_ris.__version__ == "0.1.0"`

- [ ] **Step 5: 跑测试确认失败**

Run: `pip install -e '.[test]' && pytest tests/test_package.py -v`
Expected: FAIL（模块未导出）

- [ ] **Step 6: 补全 `__init__.py` 使测试过**

- [ ] **Step 7: 测试转绿并提交**

Run: `pytest tests/ -v` → PASS；`git add -A && git commit -s -m "chore: scaffold sionna-ris package"`

---

### Task 2: PanelSpec（排布参数 + 显式位置逃生口）

**Files:**
- Create: `src/sionna_ris/panel.py`
- Test: `tests/test_panel.py`

**Interfaces:**
- Consumes: numpy
- Produces: `PanelSpec(center, normal, layout=None, positions=None, element_factor=None)`；`.element_positions -> [N,3]`；`.num_elements -> int`；`layout` 为 `(nx, ny, spacing)` 三元组，在面板平面内按 in-plane 轴展开，中心对齐

- [ ] **Step 1: 写失败测试 `tests/test_panel.py`**

```python
def test_layout_positions_axis_aligned():
    # 法向 +y，4x4 间距 0.1：16 个点，x/z 跨度 [-0.15, 0.15]
    spec = PanelSpec(center=[1.0, 2.0, 1.5], normal=[0, 1, 0], layout=(4, 4, 0.1))
    pos = spec.element_positions
    assert pos.shape == (16, 3)
    assert np.allclose(pos[:, 1], 2.0)
    assert pos[:, 0].min() == pytest.approx(0.85) and pos[:, 0].max() == pytest.approx(1.15)
    assert pos[:, 2].min() == pytest.approx(1.35) and pos[:, 2].max() == pytest.approx(1.65)

def test_layout_positions_rotated():
    # Review Focus #1：法向绕 z 转 90 度，同样的 layout 得到旋转后的位置
    spec = PanelSpec(center=[0, 0, 0], normal=[1, 0, 0], layout=(2, 1, 0.5))
    pos = spec.element_positions
    assert np.allclose(np.linalg.norm(pos, axis=1), 0.25)

def test_explicit_positions_passthrough():
    pos_in = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    spec = PanelSpec(center=[0, 0, 0], normal=[0, 1, 0], positions=pos_in)
    assert np.array_equal(spec.element_positions, pos_in)

def test_validation_errors():
    with pytest.raises(ValueError):  # layout 与 positions 同时给
        PanelSpec(center=[0, 0, 0], normal=[0, 1, 0], layout=(2, 2, 0.1),
                  positions=np.zeros((2, 3)))
    with pytest.raises(ValueError):  # 都不给
        PanelSpec(center=[0, 0, 0], normal=[0, 1, 0])
    with pytest.raises(ValueError):  # 零间距
        PanelSpec(center=[0, 0, 0], normal=[0, 1, 0], layout=(2, 2, 0.0))
    with pytest.raises(ValueError):  # 法向未归一
        PanelSpec(center=[0, 0, 0], normal=[0, 2, 0], layout=(2, 2, 0.1))
```

- [ ] **Step 2: 跑测试确认失败**

Run: `pytest tests/test_panel.py -v`
Expected: FAIL（`PanelSpec` 未定义）

- [ ] **Step 3: 实现 `PanelSpec`**

法向归一化；in-plane 轴由法向正交补全（任选确定性的补全，如取与法向最不平行的坐标轴做叉积）；layout 在 in-plane 两轴上以 `spacing` 展开，`(nx-1)/2`、`(ny-1)/2` 居中偏移；`positions` 直接透传（仍校验 shape `[N,3]`）。

- [ ] **Step 4: 测试转绿**

Run: `pytest tests/test_panel.py -v`
Expected: PASS（4 个测试）

- [ ] **Step 5: 提交**

```bash
git add src/sionna_ris/panel.py tests/test_panel.py
git commit -s -m "feat(panel): PanelSpec with layout and explicit positions"
```

---

### Task 3: PhaseSchedule（帧级相位表 + 序列抽象）

**Files:**
- Create: `src/sionna_ris/phase.py`
- Test: `tests/test_phase.py`

**Interfaces:**
- Consumes: numpy
- Produces: `PhaseSchedule(phases: [T,N])`（弧度 float 或复数）；`.as_complex() -> [T,N]`；`len(schedule) == T`；`.num_elements == N`

- [ ] **Step 1: 写失败测试 `tests/test_phase.py`**

```python
def test_radians_to_complex():
    sched = PhaseSchedule(np.array([[0.0, np.pi]]))       # T=1, N=2
    got = sched.as_complex()
    assert np.allclose(got, [[1.0 + 0j, -1.0 + 0j]])

def test_complex_passthrough():
    z = np.array([[1 + 1j, 2 + 0j]])
    assert np.array_equal(PhaseSchedule(z).as_complex(), z)

def test_num_elements_and_len():
    sched = PhaseSchedule(np.zeros((7, 32)))
    assert len(sched) == 7 and sched.num_elements == 32

def test_validation_errors():
    # Review Focus #3：形状错误必须报错
    with pytest.raises(ValueError):
        PhaseSchedule(np.zeros(32))                 # 1-D
    with pytest.raises(ValueError):
        PhaseSchedule(np.zeros((0, 32)))            # T=0
    with pytest.raises(ValueError):
        PhaseSchedule(np.array([["a", "b"]]))       # 非数值
```

- [ ] **Step 2: 跑测试确认失败**

Run: `pytest tests/test_phase.py -v`
Expected: FAIL

- [ ] **Step 3: 实现 `PhaseSchedule`**

弧度输入转 `np.exp(1j * phases)`；复数输入原样（校验 dtype 为 complex）；ndim==2 且 `shape[0] >= 1`、`shape[1] >= 1`，否则 `ValueError`。

- [ ] **Step 4: 测试转绿** Run: `pytest tests/test_phase.py -v` Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/sionna_ris/phase.py tests/test_phase.py
git commit -s -m "feat(phase): PhaseSchedule with radians/complex input"
```

---

### Task 4: 自由空间逐对信道内核

**Files:**
- Create: `src/sionna_ris/geometry.py`
- Test: `tests/test_geometry.py`

**Interfaces:**
- Consumes: numpy
- Produces: `free_space_channel(from_pts [A,3], to_pts [B,3], wavelength, amplitude=1.0, exponent=1.0) -> [A,B] complex`，值 `amplitude * exp(+j*2*pi*d/wavelength) / d**exponent`

- [ ] **Step 1: 写失败测试 `tests/test_geometry.py`**

```python
def test_sign_convention_pinned():
    # Review Focus #4：e^{+jkd} 符号钉死。λ=0.01，d=0.005 -> 相位 +pi/2
    a = np.array([[0.0, 0, 0]]); b = np.array([[0.005, 0, 0]])
    h = free_space_channel(a, b, wavelength=0.01, amplitude=1.0)
    assert h.shape == (1, 1)
    assert np.isclose(h[0, 0].real, 0.0, atol=1e-12)
    assert np.isclose(h[0, 0].imag, 1.0 / 0.005)   # e^{+j pi/2}=+j

def test_amplitude_law_parameters():
    a = np.array([[0.0, 0, 0]]); b = np.array([[2.0, 0, 0]])
    h = free_space_channel(a, b, wavelength=1.0, amplitude=np.sqrt(0.1), exponent=1.0)
    assert np.isclose(abs(h[0, 0]), np.sqrt(0.1) / 2.0)

def test_coincident_raises():
    # Review Focus #2：d -> 0 不许静默 inf
    a = np.array([[0.0, 0, 0]]); b = np.array([[0.0, 0, 0]])
    with pytest.raises(ValueError):
        free_space_channel(a, b, wavelength=0.01)

def test_symmetry_of_distance():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 3)); b = rng.normal(size=(4, 3))
    h = free_space_channel(a, b, wavelength=0.01)
    assert np.allclose(abs(h), abs(free_space_channel(b, a, wavelength=0.01)).T)
```

- [ ] **Step 2: 跑测试确认失败** Run: `pytest tests/test_geometry.py -v` Expected: FAIL

- [ ] **Step 3: 实现 `free_space_channel`**

成对距离 `d = norm(a[:,None]-b[None,:], axis=-1)`；`d < 1e-9` 抛 `ValueError`；返回 `amplitude * np.exp(1j*2*np.pi*d/wavelength) / d**exponent`。

- [ ] **Step 4: 测试转绿** Run: `pytest tests/test_geometry.py -v` Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/sionna_ris/geometry.py tests/test_geometry.py
git commit -s -m "feat(geometry): free-space channel kernel with e^{+jkd}"
```

---

### Task 5: RISChannel 组合与 CIR

**Files:**
- Create: `src/sionna_ris/channel.py`
- Test: `tests/test_channel.py`

**Interfaces:**
- Consumes: `PhaseSchedule`（Task 3）；`geometry.free_space_channel` 的约定
- Produces: `RISChannel(h_tx [A,N], h_rx [N,B], wavelength)`；`.apply(schedule) -> [T,B,A]`（`H(t)[b,a] = Σ_n h_rx[n,b] * Φ_n(t) * h_tx[a,n]`（无共轭；`Φ_n(t) = exp(1j·phi_n(t))`，与参考管线 data_ch4 的 signal_y_batch 一致，由黄金测试帧 1 对拍钉死））；`.cir() -> (delays, amps)`，`delays = (d_tx + d_rx)/c >= 0`， amps 为各阵元两跳复增益，约定写入模块文档字符串

- [ ] **Step 1: 写失败测试 `tests/test_channel.py`**

```python
def _two_element_case():
    # 2 阵元、2 端点，手算可验
    tx = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    el = np.array([[0.0, 1, 0], [0.0, -1, 0]])
    rx = np.array([[0.0, 2, 0]])
    return tx, el, rx

def test_apply_matches_manual_sum():
    tx, el, rx = _two_element_case()
    lam = 0.01
    h_tx = free_space_channel(tx, el, lam)      # [2,2]
    h_rx = free_space_channel(rx, el, lam).T    # [2,1]
    ch = RISChannel(h_tx, h_rx, lam)
    sched = PhaseSchedule(np.array([[0.0, 0.0]]))
    H = ch.apply(sched)                          # [1,1,2]
    assert H.shape == (1, 1, 2)
    manual = (h_rx[:, 0][:, None] * h_tx).sum(axis=1)   # Φ=I
    assert np.allclose(H[0, 0], manual)

def test_n_squared_gain_with_conjugate_phases():
    # N 个等距阵元、共轭相位 -> |H| 约为单阵元的 N 倍（幅度相加）
    n = 8
    el = np.zeros((n, 3)); el[:, 0] = np.arange(n) * 0.005
    tx = np.array([[-10.0, 0, 0.0]]); rx = np.array([[10.0, 0, 0.0]])
    lam = 0.01
    h_tx = free_space_channel(tx, el, lam); h_rx = free_space_channel(rx, el, lam).T
    ch = RISChannel(h_tx, h_rx, lam)
    conj_phase = -np.angle(h_tx[0] * h_rx[:, 0])          # 共轭匹配
    H = ch.apply(PhaseSchedule(conj_phase[None, :]))[0, 0, 0]
    single = ch.apply(PhaseSchedule(np.zeros((1, n))))[0, 0, 0] / n
    assert np.isclose(abs(H) / abs(single), n, rtol=0.05)

def test_reciprocity_under_endpoint_exchange():
    rng = np.random.default_rng(1)
    tx = rng.normal(size=(3, 3)); rx = rng.normal(size=(4, 3))
    el = rng.normal(size=(5, 3)); lam = 0.01
    h_tx = free_space_channel(tx, el, lam); h_rx = free_space_channel(rx, el, lam).T
    H = RISChannel(h_tx, h_rx, lam).apply(PhaseSchedule(np.zeros((2, 5))))
    H_swapped = RISChannel(h_rx.T, h_tx.T, lam).apply(PhaseSchedule(np.zeros((2, 5))))
    assert np.allclose(H, np.swapaxes(H_swapped, 1, 2))   # 交换收发 -> 转置

def test_cir_positive_delays():
    tx = np.array([[0.0, 0, 0]]); el = np.array([[1.0, 0, 0], [2.0, 0, 0]])
    rx = np.array([[3.0, 0, 0]])
    ch = RISChannel(free_space_channel(tx, el, 0.01),
                    free_space_channel(rx, el, 0.01).T, 0.01)
    delays, amps = ch.cir()
    assert np.all(delays >= 0)
    assert np.allclose(delays, (1.0 + 2.0) / 3e8) or len(delays) == 2
    assert np.allclose(np.sort(delays), [(1 + 3) / 3e8, (2 + 2) / 3e8])
```

- [ ] **Step 2: 跑测试确认失败** Run: `pytest tests/test_channel.py -v` Expected: FAIL

- [ ] **Step 3: 实现 `RISChannel`**

`apply`：`np.einsum("nb,tn,an->tba", h_rx, Phi, h_tx)`；`cir`：时延 `(norm(tx-el)+norm(el-rx))/c` 按阵元展开，幅度 `h_tx[a,n]*h_rx[n,b]` 乘积（单端点情形），多端点时 CIR 按端点对展开并文档说明。模块文档字符串写死 D13 变换约定。

- [ ] **Step 4: 测试转绿** Run: `pytest tests/test_channel.py -v` Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/sionna_ris/channel.py tests/test_channel.py
git commit -s -m "feat(channel): RISChannel composition and CIR"
```

---

### Task 6: 遮挡协议与外部掩码

**Files:**
- Create: `src/sionna_ris/occlusion.py`
- Test: `tests/test_occlusion.py`

**Interfaces:**
- Consumes: numpy
- Produces: `Sphere(center [3], radius)`；`mask_from_spheres(from_pts [A,3], to_pts [B,3], spheres) -> [A,B]`（0/1，判据 = 球心到线段距离 < radius，与 `occlusion.py` 的 ETA 判据等价）；`ExternalMaskProvider(masks: dict)`，`.tx_mask -> [A,N]`、`.rx_mask -> [N,B]`；`OcclusionProvider` 协议（按腿 `__call__(from_pts, to_pts, occluders) -> mask`）

- [ ] **Step 1: 写失败测试 `tests/test_occlusion.py`**

```python
def test_mask_from_spheres_matches_point_segment_criterion():
    # 球心 (0,0,0) r=0.05；线段从 (-1,0,0) 到 (1,0,0) 穿过球心 -> 掩码 0
    a = np.array([[-1.0, 0, 0]]); b = np.array([[1.0, 0, 0]])
    m = mask_from_spheres(a, b, [Sphere([0, 0, 0], 0.05)])
    assert m.shape == (1, 1) and m[0, 0] == 0
    # 线段从 (0,1,0) 到 (1,1,0)，到球心距离 1 > 0.05 -> 掩码 1
    a2 = np.array([[0.0, 1, 0]]); b2 = np.array([[1.0, 1, 0]])
    assert mask_from_spheres(a2, b2, [Sphere([0, 0, 0], 0.05)])[0, 0] == 1

def test_external_mask_provider_shapes():
    prov = ExternalMaskProvider({"tx": np.ones((3, 4)), "rx": np.ones((4, 5))})
    assert prov.tx_mask.shape == (3, 4) and prov.rx_mask.shape == (4, 5)

def test_mask_shape_mismatch_raises():
    # Review Focus #5：形状不匹配必须抛错，不许广播
    with pytest.raises(ValueError):
        ExternalMaskProvider({"tx": np.ones((3, 4)), "rx": np.ones((9, 5))})
```

- [ ] **Step 2: 跑测试确认失败** Run: `pytest tests/test_occlusion.py -v` Expected: FAIL

- [ ] **Step 3: 实现 `occlusion.py`**

球到线段距离用叉积模长除以线段长；端点在线段上的投影参数裁到 [0,1]（线段而非直线）。`ExternalMaskProvider` 校验 tx/rx 掩码的阵元维一致，不一致抛 `ValueError`。

- [ ] **Step 4: 测试转绿** Run: `pytest tests/test_occlusion.py -v` Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/sionna_ris/occlusion.py tests/test_occlusion.py
git commit -s -m "feat(occlusion): sphere mask criterion and external mask provider"
```

---

### Task 7: FreeSpaceBackend

**Files:**
- Create: `src/sionna_ris/backend/__init__.py`、`src/sionna_ris/backend/base.py`、`src/sionna_ris/backend/free_space.py`
- Test: `tests/test_free_space_backend.py`

**Interfaces:**
- Consumes: `PanelSpec`（Task 2）、`geometry.free_space_channel`（Task 4）、`occlusion`（Task 6）
- Produces: `Backend` 协议（`tx_to_elements` / `elements_to_rx` / `per_element_channels`，见文件结构节）；`FreeSpaceBackend()`；`occluders` 接受 `Sequence[Sphere]` 或 `ExternalMaskProvider`

- [ ] **Step 1: 写失败测试 `tests/test_free_space_backend.py`**

```python
def test_end_to_end_hand_computed():
    tx = np.array([[0.0, 0, 0], [2.0, 0, 0]])
    panel = PanelSpec(center=[1.0, 1, 0], normal=[0, 1, 0], layout=(2, 1, 1.0))
    rx = np.array([[1.0, 3, 0]])
    be = FreeSpaceBackend()
    ch = be.per_element_channels(tx, rx, panel, wavelength=0.01)
    assert ch.h_tx.shape == (2, 2) and ch.h_rx.shape == (2, 1)
    # 手算：阵元0 (0.5,1,0)，tx0 到它 d=sqrt(0.25+1)
    d = np.sqrt(0.25 + 1.0)
    assert np.isclose(abs(ch.h_tx[0, 0]), 1.0 / d)

def test_sphere_occluder_zeros_leg():
    # 遮挡体挡在 tx0 与阵元0 之间
    tx = np.array([[0.0, 0, 0]]); panel = PanelSpec(center=[0.0, 5, 0], normal=[0, 1, 0],
                                                    layout=(1, 1, 1.0))
    rx = np.array([[0.0, 10, 0]])
    be = FreeSpaceBackend()
    ch_free = be.per_element_channels(tx, rx, panel, 0.01)
    ch_blocked = be.per_element_channels(tx, rx, panel, 0.01,
                                         occluders=[Sphere([0.0, 2.5, 0], 0.5)])
    assert abs(ch_free.h_tx[0, 0]) > 0 and ch_blocked.h_tx[0, 0] == 0

def test_rotated_panel_end_to_end():
    # Review Focus #1：旋转面板端到端不等于轴对齐面板
    tx = np.array([[0.0, 0, 0]]); rx = np.array([[1.0, 0, 0]])
    p_axis = PanelSpec(center=[0.5, 1, 0], normal=[0, 1, 0], layout=(2, 1, 1.0))
    p_rot = PanelSpec(center=[0.5, 0, 1], normal=[0, 0, 1], layout=(2, 1, 1.0))
    be = FreeSpaceBackend()
    h1 = be.per_element_channels(tx, rx, p_axis, 0.01).h_tx
    h2 = be.per_element_channels(tx, rx, p_rot, 0.01).h_tx
    assert not np.allclose(h1, h2)
```

- [ ] **Step 2: 跑测试确认失败** Run: `pytest tests/test_free_space_backend.py -v` Expected: FAIL

- [ ] **Step 3: 实现三个文件**

`base.py` 用 `typing.Protocol` 定义 Backend；`free_space.py`：阵元位置取 `panel.element_positions`，`h_tx = free_space_channel(tx, elements, ...)`，`h_rx = free_space_channel(rx, elements, ...).T`；`occluders` 为 Sphere 序列时用 `mask_from_spheres` 按腿生成掩码相乘，为 `ExternalMaskProvider` 时直接乘。

- [ ] **Step 4: 测试转绿** Run: `pytest tests/test_free_space_backend.py -v` Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/sionna_ris/backend/ tests/test_free_space_backend.py
git commit -s -m "feat(backend): free-space backend with sphere occlusion"
```

---

### Task 8: 黄金夹具（vendor + 对拍）

**Files:**
- Create: `tools/extract_golden.py`、`tests/golden/zy_lwd_v1.npz`（生成物）、`tests/golden/test_golden.py`、`tests/golden/PROVENANCE.md`
- Read-only: `C:\ai-workspace\qoder\zy-lwd\sensing_reconstruction\`（抽取时用，CI 不依赖）

**Interfaces:**
- Consumes: Task 7 的 `FreeSpaceBackend`；zy-lwd 的 `data_ch4` / `occlusion` / `setup`
- Produces: `tests/golden/zy_lwd_v1.npz`：键 `panel_centers [2,3]`、`aps [12,3]`、`roi_centers [4096,3]`、`irs_elements [32,3]`、`phase_schedule [8,32]`、`v_A_S/v_S_A/v_S_R/v_R_S`（各链路遮挡掩码，形状同 `data_ch4` 的 V）、`expected_A_R [32,12]`（不乘掩码口径）、`expected_S_R [4096,32]`（乘 `v_S_R` 口径）、`expected_H_t0 [4096,12]`（帧 0、面板 0 的单面板两跳合成：`(S_R⊙V) diag(Φ(t0)) A_R`）、`cond_feature [80]`（Task 10 用）

- [ ] **Step 1: 定位 224 值相位表的来源**

Run: 在 `C:\ai-workspace\qoder\zy-lwd` 下 grep 相位调度表的存储位置（`_template_ceiling.py`、`_build_cond_cache.py`、`runs_*` 目录）。
Expected: 找到则记下路径与加载方式；找不到则按 Step 2 用确定性合成表（seed 固定，写进 PROVENANCE）。

- [ ] **Step 2: 写 `tools/extract_golden.py`**

脚本把 zy-lwd 路径加入 `sys.path`，import `setup`、`data_ch4 as D4`、`occlusion`；取一个确定场景（`roi_occ` 用固定 seed 或 vendored 样本）；调 `D4.precompute_ch4()`、`D4.link_masks()`；按 `signal_y_batch` 口径导出：`expected_A_R = H["A_R"]`（不乘掩码）、`expected_S_R = H["S_R"] * v["S_R"]`、`expected_H_t0 = (H["S_R"][:, :16] * v["S_R"][:, :16]) @ np.diag(exp(1j*phi_t0[:16])) @ H["A_R"][:16]`（帧 0、面板 0）；`cond_feature` 用 `D4.signal_y_batch(add_noise=False)` 的 `y` 拼 `D4.cond_feature`；全部存 npz。脚本头部注明：只在有 zy-lwd 的环境跑一次，产物即 CI 输入。

- [ ] **Step 3: 跑抽取，确认产物形状**

Run: 在 zy-lwd 可用环境执行 `python tools/extract_golden.py`
Expected: npz 生成，`expected_Hs` 形状 `[12,12]`、`phase_schedule` 形状 `[8,32]`、`cond_feature` 形状 `[80]`

- [ ] **Step 4: 写失败测试 `tests/golden/test_golden.py`**

```python
@pytest.fixture(scope="module")
def golden():
    with np.load(Path(__file__).parent / "zy_lwd_v1.npz") as z:
        return {k: z[k] for k in z.files}

def _panel_from_elements(golden, idx):
    # 显式位置逃生口：阵元位置直接来自 vendored 数据，排除布局推导差异
    els = golden["irs_elements"]
    half = len(els) // 2
    block = els[:half] if idx == 0 else els[half:]
    return PanelSpec(center=golden["panel_centers"][idx], normal=[0, 1, 0],
                     positions=block)

def test_a_r_matches(golden):
    be = FreeSpaceBackend()
    aps = golden["aps"]                       # [12,3]
    panel = _panel_from_elements(golden, 0)
    # signal_y_batch 口径：A_R 不乘掩码；幅度律 sqrt(0.1)/d，λ=0.01 m
    got = be.tx_to_elements(aps, panel, wavelength=0.01,
                            amplitude=np.sqrt(0.1)).T          # [16,12]
    exp = golden["expected_A_R"][:16]
    rel = np.abs(got - exp) / (np.abs(exp) + 1e-30)
    assert rel.max() < 1e-4
    print(f"golden A_R max rel err = {rel.max():.3e}")

def test_s_r_matches_with_vendored_mask(golden):
    be = FreeSpaceBackend()
    roi = golden["roi_centers"]               # [4096,3]
    panel = _panel_from_elements(golden, 0)
    # S_R 口径：乘 V["S_R"]（signal_y_batch:167 乘掩码）；面板 0 = 前 16 阵元
    got = be.elements_to_rx(roi, panel, wavelength=0.01,
                            amplitude=np.sqrt(0.1)).T * golden["v_S_R"][:, :16]
    exp = golden["expected_S_R"][:, :16]
    rel = np.abs(got - exp) / (np.abs(exp) + 1e-30)
    assert rel.max() < 1e-4
    print(f"golden S_R max rel err = {rel.max():.3e}")

def test_apply_composed_channel_matches(golden):
    # 单块面板的合成信道 H(t)：模块 apply 与 vendored 期望对拍（H_s 层的
    # 完整四跳组合在 Task 10 example 做，这里先钉单面板两跳）
    be = FreeSpaceBackend()
    aps = golden["aps"]; roi = golden["roi_centers"]
    panel = _panel_from_elements(golden, 0)
    h_tx = be.tx_to_elements(aps, panel, 0.01, amplitude=np.sqrt(0.1))   # [12,16]
    h_rx = be.elements_to_rx(roi, panel, 0.01, amplitude=np.sqrt(0.1))  # [16,4096]
    sched = PhaseSchedule(golden["phase_schedule"][0][:16][None, :])     # 取帧 0
    H = RISChannel(h_tx, h_rx, 0.01).apply(sched)                       # [1,4096,12]
    exp = golden["expected_H_t0"]                                        # [4096,12]
    rel = np.abs(H[0] - exp) / (np.abs(exp) + 1e-30)
    assert rel.max() < 1e-4
    print(f"golden H(t0) max rel err = {rel.max():.3e}")
```

- [ ] **Step 5: 跑测试确认失败**

Run: `pytest tests/golden/test_golden.py -v`
Expected: FAIL（接口首次联通）

- [ ] **Step 6: 测试转绿**

Run: `pytest tests/golden/test_golden.py -v`
Expected: PASS，三个测试输出实际误差 << 1e-4

- [ ] **Step 7: 写 `PROVENANCE.md` 并提交**

记录：抽取日期、zy-lwd commit/环境、场景来源（seed 或场景号）、相位表来源（真实调度或合成）、口径（`signal_y_batch`）。提交 npz、脚本、测试、PROVENANCE。

```bash
git add tools/extract_golden.py tests/golden/
git commit -s -m "test(golden): vendored zy-lwd fixture and golden comparison"
```

---

### Task 9: SionnaRTBackend 与 RayTestProvider

**Files:**
- Create: `src/sionna_ris/backend/sionna_rt.py`
- Test: `tests/test_sionna_backend.py`

**Interfaces:**
- Consumes: Task 7 的 `Backend` 协议与 `RISChannel`；Task 6 的 `Sphere`；sionna-rt 2.x + mitsuba
- Produces: `SionnaRTBackend(scene=None)`；`.build_scene(panel, occluders=None)`（面板作为遮挡体入场景；返回 `(scene, panel_shape_id)`）；`RayTestProvider(scene)`：`__call__(from_pts, to_pts, occluders) -> mask`（对 occluders 对应的 mitsuba 球体 primitive 做 `ray_test`）；`.per_element_channels(...)` 同 Task 7 签名，遮挡走 RayTestProvider；`.non_ris_paths(tx, rx) -> dict`（LOS 与多径，`paths.a` 只在这里消费，返回 `{"a": ..., "tau": ..., "doppler": ...}`）

- [ ] **Step 1: API 验证脚本（先证后写）**

写一次性脚本（不进 repo 或进 `tools/`）：用 sionna-rt 建含若干球体 primitive 的场景，对已知被挡/不挡的线段调 `mi.Scene.ray_test`（或 sionna 场景暴露的等价接口），打印结果。
Run: 在 `.venv-rt`（已有 sionna-rt 2.x + mitsuba）执行
Expected: 被挡返回 True、不挡返回 False；记录实际可用的 API 名与调用方式，写进本任务实现

- [ ] **Step 2: 写失败测试 `tests/test_sionna_backend.py`**

```python
sionna = pytest.importorskip("sionna.rt")   # 无 sionna 环境跳过

def test_degenerate_matches_free_space():
    # 退化对拍：同一组球遮挡体，numpy 判据 vs ray_test 判据应一致
    tx = np.array([[0.0, 0, 0]]); rx = np.array([[0.0, 10, 0]])
    panel = PanelSpec(center=[0.0, 5, 0], normal=[0, 1, 0], layout=(2, 1, 1.0))
    spheres = [Sphere([0.0, 5, 0], 0.3)]
    fs = FreeSpaceBackend().per_element_channels(tx, rx, panel, 0.01, occluders=spheres)
    be = SionnaRTBackend()
    sr = be.per_element_channels(tx, rx, panel, 0.01, occluders=spheres)
    assert np.allclose(fs.h_tx, sr.h_tx, atol=1e-12)
    assert np.allclose(fs.h_rx, sr.h_rx, atol=1e-12)

def test_ray_test_masks_blocked_leg():
    tx = np.array([[0.0, 0, 0]]); rx = np.array([[0.0, 10, 0]])
    panel = PanelSpec(center=[0.0, 5, 0], normal=[0, 1, 0], layout=(1, 1, 1.0))
    be = SionnaRTBackend()
    free = be.per_element_channels(tx, rx, panel, 0.01)
    blocked = be.per_element_channels(tx, rx, panel, 0.01,
                                      occluders=[Sphere([0.0, 2.5, 0], 0.5)])
    assert abs(free.h_tx[0, 0]) > 0 and blocked.h_tx[0, 0] == 0

def test_non_ris_paths_extracted():
    # 简单空场景：LOS 路径应被提取，a/tau 形状合理
    be = SionnaRTBackend()
    comp = be.non_ris_paths(np.array([[0.0, 0, 0]]), np.array([[5.0, 0, 0]]))
    assert "a" in comp and "tau" in comp and comp["a"].size >= 1
```

- [ ] **Step 3: 跑测试确认失败/跳过**

Run: `pytest tests/test_sionna_backend.py -v`
Expected: FAIL（无 sionna 环境时 SKIP，有则 FAIL）

- [ ] **Step 4: 实现 `sionna_rt.py`**

按 Step 1 记录的 API：场景建球体 primitive（每个 Sphere 一个）；`ray_test` 按腿批量查询；面板用矩形 mesh 作遮挡体入场景（不入追踪反射路径）；`per_element_channels` 复用模块几何（D11：RIS 信道幅度律是模块自己的），仅遮挡来自 ray_test；`non_ris_paths` 调 sionna PathSolver 取 LOS/多径的 `a/tau/doppler`。

- [ ] **Step 5: 测试转绿**

Run: `pytest tests/test_sionna_backend.py -v`
Expected: PASS（退化对拍 atol 1e-12）

- [ ] **Step 6: 提交**

```bash
git add src/sionna_ris/backend/sionna_rt.py tests/test_sionna_backend.py
git commit -s -m "feat(backend): sionna-rt backend with ray-test occlusion"
```

---

### Task 10: zy-lwd 适配 example（80 维条件换源 smoke）

**Files:**
- Create: `examples/zy_lwd_adapter.py`
- Read-only: Task 8 的 npz

**Interfaces:**
- Consumes: Task 8 的 vendored 场景数据；Task 5/7 的积木
- Produces: 可运行脚本：用模块积木拼 `H_SI1`/`H_SI2`（同 `data_ch4.py:129-132` 结构）与 `cond_feature`，与 vendored `cond_feature [80]` 对拍

- [ ] **Step 1: 写 `examples/zy_lwd_adapter.py` 主体**

从 npz 读场景；两块面板各建 `PanelSpec`；AP 到 IRS、IRS 到 ROI 的逐阵元积木用 `FreeSpaceBackend` 算；按 `data_ch4` 的 (4-8) 结构拼 `H_SI1/H_SI2/H_SR`；`cond_feature` 拼接；打印与 vendored 期望的相对误差。

- [ ] **Step 2: 跑脚本确认误差越界或通过**

Run: `python examples/zy_lwd_adapter.py`
Expected: 相对误差 < 1e-4（与黄金测试同门）

- [ ] **Step 3: 收敛到通过并提交**

若超门：定位是积木口径、掩码口径还是组合结构差异，修到过；把结论写进 example 头部注释。

```bash
git add examples/zy_lwd_adapter.py
git commit -s -m "example: zy-lwd condition-cache source swap smoke"
```

---

### Task 11: 工程门（lint / 全测 / README / 文档归位）

**Files:**
- Modify: `README.md`（完整双语）、`pylintrc`（按需）
- Create: `.github/workflows/ci.yml`（pytest + pylint）

- [ ] **Step 1: 全量测试**

Run: `pytest tests/ -v`
Expected: 全 PASS（golden 打印实际误差）

- [ ] **Step 2: pylint 达 10.00/10**

Run: `pylint --rcfile=pylintrc src/`
Expected: `10.00/10`；不到则修代码或调 pylintrc（禁盲目 disable）

- [ ] **Step 3: 写 README（英中双语）**

内容：模块是什么（RIS 信道模块 for Sionna RT）、五步数据流、两个后端、快速开始（FreeSpaceBackend 三行示例）、黄金基准说明、许可与引用、DCO 说明。

- [ ] **Step 4: CI 工作流**

`.github/workflows/ci.yml`：push/PR 触发，`pip install -e '.[test]'` + `pytest` + `pylint`；sionna extra 的测试标记为可选 job。

- [ ] **Step 5: 文档归位并提交**

把 spec 与 plan 从 `github-6G/docs/superpowers/` 拷入 repo `docs/superpowers/`（原处保留）。

```bash
git add README.md pylintrc .github/workflows/ci.yml docs/
git commit -s -m "docs: bilingual README, CI, spec/plan in repo"
```

---

## Self-Review 记录

**Spec 覆盖核对：**

- D1 通用优先 → Global Constraints「内核零场景常数」+ Task 2/3/7 全参数化
- D2 上游形状 → Task 1 Apache/SPDX/DCO + Task 11 CI
- D3 阵元级精度 → Task 4/5/7 逐阵元实现；近场正确性由 Task 8 黄金对拍保证
- D4 相位动态帧级 → Task 3 `PhaseSchedule`；连续时间 seam = `__len__/__getitem__` 序列抽象
- D5 无优化器 → 无任何优化代码
- D10 架构修订 → Task 9（ray_test 遮挡、面板仅遮挡体、非 RIS 单独输出）；Task 7 无路径依赖
- D11 幅度契约 → Task 4 参数化幅度律；Task 9 `non_ris_paths` 单独消费 `paths.a`
- D12 黄金口径 → Task 8（`signal_y_batch` 口径、两层对拍、1e-4 硬门、记录实际误差）
- D13 复数约定 → Task 4 符号钉死测试 + Task 5 CIR 测试 + 模块文档字符串
- D14 夹具来源 → Task 8（vendor + PROVENANCE + CI 不依赖 zy-lwd）
- 遮挡体口径 → Task 6 `mask_from_spheres` 与 `occlusion.py` 判据等价测试 + Task 8/9 同题对拍
- 积木与组合 → Task 10 example 拼四跳

**Review Focus 绑定：** #1→Task 2/7 旋转测试；#2→Task 4 ValueError；#3→Task 3 形状校验；#4→Task 4/5 符号与 CIR 测试；#5→Task 6 形状不匹配抛错。

**类型一致性：** `RISChannel(h_tx [A,N], h_rx [N,B])` 在 Task 5/7/8/9/10 一致；`PhaseSchedule(phases [T,N])` 在 Task 3/5 一致；`per_element_channels(...)` 签名 Task 7/9 一致；`occluders` 在 Task 6/7/9 同为 `Sequence[Sphere] | ExternalMaskProvider`。

**比例：** 计划以签名、测试断言、命令为主，函数体只出现在签名与测试不能确定的算法处（ einsum 形式、球线段距离、ray_test 批量方式）。
