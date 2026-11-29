# RIS/IRS 模块设计（v1）

日期：2026-11-29（v2：纳入 builder check 结果与用户裁决）
状态：待用户验收
位置说明：本文件暂存于 `C:\ai-workspace\kimi\github-6G\docs\superpowers\specs\`，repo 创建后原样移入 `docs/superpowers/specs/`。

v2 修订记录：builder check（subagent 读文档 + 读 sionna-rt 源码 + 读 zy-lwd 解析模型）发现架构甲的前提在第一个应用的场景里失效，架构已修订（D10）；另有幅度契约、黄金测试口径、复数约定、夹具来源四项由用户裁决后补入（D11-D14）。

## Intent（为什么做）

Sionna RT 无 RIS 支持：本地 v2.2.0 dev 源码 grep `reflecting surface|RIS|reconfigurable` 0 命中；网络侦察（2026-11-29）无现成 sionna RIS 扩展，开源 RIS 代码集中在 MATLAB 与自写 Python（RLRIS、RISnet、Björnson RIS-fading）。ISAC 研究（用户论文线：IRS 辅助多视角点云重建）需要 RIS 辅助链路仿真，且这块是上游空白，值得占位。

目标形态：通用 RIS 信道模块。zy-lwd 是第一个应用，不是 API 的形状来源。模块按 sionna-rt 架构惯例长（场景物体、drjit、Mitsuba 集成口径），保留将来上游贡献的可能。自家 repo，不提交 NVlabs。

## 决策记录

| # | 决策 | 内容 |
|---|---|---|
| D1 | 通用优先 | zy-lwd 是一个应用；内核零场景常数 |
| D2 | 上游形状 | 独立包，不 fork sionna-rt；API 对齐其惯例 |
| D3 | 精度 | 阵元级逐路（近场正确）。zy-lwd 场景 Fraunhofer 距离约 18 m（λ=0.01 m、面板跨度 0.3 m），房间尺度数米，远场近似不成立，「必须离散」是几何决定的 |
| D4 | 相位动态 | v1 帧级调度表；相位源抽象成「一串配置」，迁连续调节不动内核 |
| D5 | v1 无优化器 | 模块只算给定相位下的信道；优化留给应用层（论文口径：无在线优化模块） |
| D6 | 架构甲 | 后处理施加器（v2 已修订，见 D10） |
| D7 | 验收标准 A | 黄金基准 = 复现 `data_ch4.py` 解析结果；场景参数全外置 |
| D8 | 面板规格 | 排布参数推导为主（中心+姿态+Nx×Ny+间距），留显式位置数组逃生口 |
| D9 | 遮挡（v2 修订） | 自由空间后端只吃外部掩码 + provider seam；sionna 后端实现几何 provider（ray_test）。两后端能力不对称写进文档 |
| D10 | 架构修订（v2 新增） | sionna 后端不依赖 `paths.objects` 找面板路径。逐阵元 RIS 链路的存在性由模块自己的逐腿射线测试判定；面板物体在 sionna 场景里只当遮挡体，不当被追踪的反射面；sionna 提供场景几何、遮挡、天线、非 RIS 多径 |
| D11 | 幅度契约（v2 新增） | `H(t)` 只含 RIS 两跳，用模块自己的参数化幅度律（默认忠于夹具 `A/d` 形式，常数外置）；直连与多径单独一路输出；`paths.a` 只消费于非 RIS 分量；两后端做无遮挡退化对拍 |
| D12 | 黄金测试口径（v2 新增） | 对拍两层：链路矩阵层 + 合成信道 `H_s` 层；相对误差上界 1e-4（complex64 约 7 位十进制，4096 项求和累加误差远小于此），依据写进文档，不许调容差调到过；掩码口径 = `signal_y_batch`（AP 到 IRS 链路不乘遮挡掩码） |
| D13 | 复数约定（v2 新增） | 内核 passband `e^{+jkd}`（忠于夹具，即阵列/导向矢量约定）；CIR 时间零点取 TX 发射时刻、抽头时延全为正；变换约定显式声明：`H(f) = Σ a_p e^{+j2πfτ_p}`，重建用 `IFT 取 e^{+j2πft}` 符号（自洽，防实施者写成负时延）；sionna 后端在边界做共轭转换。**v2.1 事实修正**：sionna 的 `paths.a` 是纯幅度（LOS 处为实数，`|a|=1/(4πd)`），载波相位在 `tau`，全信道为 `a·e^{-j2πfτ}`；故边界转换是 `a·e^{+j2πfτ}`（`non_ris_paths(convention="module")`），不是对 `a` 取共轭 |
| D14 | 夹具来源（v2 新增） | 全部 vendor 进 repo，CI 不依赖 `C:\ai-workspace\qoder\zy-lwd`；224 值相位表优先用论文真实调度（可从 checkpoint 抽取时），否则确定性合成表并在文档注明强度差别 |

## 架构修订的事实依据（D10）

ch4 场景几何：面板中心 `[1.0, 2.0, 1.5]` 与 `[-1.0, -1.0, 1.5]`（`occlusion.py:80`），阵元 z 落在 [1.35, 1.65]；AP 天线 z=0（`data_ch4.py:15-20`），UE z=0（`data_ch4.py:44`）。镜面反射点 z 是两端 z 的凸组合，必为 0，落在面板 z 范围外。故 sionna image method 在该场景找不到任何 AP 到面板到 UE 的单跳路径，原架构第 3 步（`paths.objects` 挑路径）对第一个应用返回空。

物理根因：逐阵元 RIS 的存在性本来就不靠镜面反射点。阵元是可编程重新辐射的点，不是镜子；链路存在性 = 每根阵元腿的 LOS。这正是 D3「必须离散」的物理理由。

## Goals（v1 交付物）

1. `PanelSpec`：中心、姿态、排布参数（Nx×Ny、间距、形状）或显式 `[N,3]` 位置；阵元因子可插（默认各向同性）。
2. `PhaseSchedule`：`[T,N]` 相位表（弧度或复数）；「帧」的语义在内核之外。
3. `FreeSpaceBackend`：纯几何逐阵元两跳信道；吃外部遮挡掩码；黄金基准后端；不依赖 sionna。
4. `SionnaRTBackend`：场景 helper（面板作为遮挡体入场景）+ 逐阵元腿射线遮挡测试（mitsuba `ray_test`）+ 非 RIS 分量提取（`Paths` 的 LOS 与多径，`paths.a` 只在这里消费）。
5. 结果对象：逐阵元信道 `h_tx`/`h_rx`、逐配置 RIS 端到端信道 `H(t)`、CIR（D13 约定）、非 RIS 分量（单独一路）。
6. 测试：黄金夹具（zy-lwd 场景：2 面板、4×4、0.1 m、λ=0.01 m、`sqrt(0.1)/d`、224 值相位表，按 D12 口径对拍）；属性测试（互易性、共轭相位 N² 增益上界、2-bit 量化损失约 1 dB、单点近似近场偏差）；两后端无遮挡退化对拍（D11）。
7. 工程：Apache-2.0 + SPDX 头、DCO sign-off 提交、pylint 10.00/10、CI 跑黄金 + 属性测试。

## Non-goals（v1 明确不做）

- 相位优化器 / 策略网络（应用层）
- RIS-RIS 多跳、透射型 RIS、有源 RIS
- 运动几何 / 多普勒（RCSSolver 是另一条线）
- 连续时间相位调度（seam 已留，v1 帧级）
- Mitsuba 级插件
- 面板作为 sionna 被追踪反射面（D10 起不再是本模块的路径；原「占位材质 + 除回」设计作废）
- 自由空间后端内置几何遮挡（provider seam 已留，几何 provider 只在 sionna 后端实现）

## Anti-goals（怎样算失败）

- 内核出现任何场景常数（32、224、80、0.01、sqrt(0.1)）
- 黄金测试靠容差糊过
- 为通用把 API 抽象到 zy-lwd 跑不通（通用性以第一个应用能跑通为证）

## Constraints

- 上游形状：命名与类型对齐 sionna-rt 惯例；drjit 张量只出现在 sionna 后端边界
- 载波约定：解析后端忠于夹具的 λ=0.01 m；sionna 后端用自己的约定（29.9792458 GHz）；30.0000 vs 29.9792458 GHz 的 2.4 rad 差异只在夹具层显式化
- 复数约定：D13
- Sionna 版本：2.x（本地 2.2.0 dev clone 与 2.0.1 released 均已装）
- 环境：Python 3.11.9，Windows + CUDA（RTX 5060），复用现有 `.venv-rt`

## Approaches（考虑过）

| 方案 | 做法 | 判定 |
|---|---|---|
| 甲 后处理施加器 | sionna-rt 原样依赖；RIS 信道由模块从逐阵元几何算；sionna 贡献遮挡、天线、非 RIS 多径 | **选定**（v2 修订后形态，见 D10） |
| 乙 fork 打补丁 | path solver 内加 RIS 类 | 否。分叉维护；与「不提交」阶段矛盾；上游化要重剥 |
| 丙 Mitsuba 插件 | 自定义 BSDF 做可编程相位屏 | 否。BSDF 管方向不管场相位；要么把阵元模型降级成微反射镜，要么写出不合物理的插件 |

## 数据流（v2 修订版）

1. 建场景：sionna-rt 场景照常搭（墙、家具、AP、UE）；面板由 `add_ris_panel` 作为遮挡体加入（可见性供 ray_test 用，不承担反射）。
2. 逐阵元腿遮挡：对每根（端点, 阵元）腿按 provider 签名 `(from, to, occluders)` 求掩码（TX 腿、RX 腿各一次），遮挡体集由应用显式给（见遮挡体集合口径）。几何静态，掩码只算一次。
3. 逐阵元信道：按 D11 幅度律算 `h_tx`、`h_rx`（几何来自 `PanelSpec` 与端点坐标，不依赖追踪路径）。
4. 施加相位：`H(t)[b,a] = Σ_n h_rx[n,b]·Φ_n(t)·h_tx[a,n]（无共轭；th = exp(1j·phi)，与参考管线 data_ch4 的 signal_y_batch 一致）`，每个配置一次矩阵乘；几何只追一次，相位调度随便换。
5. 非 RIS 分量：PathSolver 照常跑，LOS 与多径作为单独一路输出；`paths.a` 只在这里消费。

自由空间后端同构，只是第 2 步换成吃外部掩码，第 5 步没有。

### 积木与组合

模块的核心输出是逐阵元两跳积木（`h_tx`：各端点到各阵元；`h_rx`：各阵元到各端点）。`H(t)[b,a] = Σ_n h_rx[n,b]·Φ_n(t)·h_tx[a,n]（无共轭；th = exp(1j·phi)，与参考管线 data_ch4 的 signal_y_batch 一致）` 只是「TX 经 RIS 到 RX」这一种组合的便捷聚合。应用可自行组合更高阶路径：zy-lwd 的 `H_SI1`/`H_SI2`（`data_ch4.py:129-132`）是 AP 到 IRS 到 ROI 到 AP 的四跳，用积木加场景点信道拼成，模块不内置这种组合。场景离散化（4096 个 ROI 体素）同属应用层，模块只认端点坐标集合。

## 遮挡 provider 契约

- provider 按腿调用：`(from_points, to_points, occluders) -> mask`，内核调两次（TX 腿、RX 腿）。比一次三输入干净，两腿可用不同遮挡体集。
- `occluders` 是显式遮挡体集合（球：中心 + 半径；或网格），由应用给。**不是「sionna 场景里有什么就挡什么」**。
- v1 两个实现：`ExternalMaskProvider`（外部数组，自由空间后端用）、`RayTestProvider`（对 occluders 做射线求交，sionna 后端用；球遮挡体即点到线段距离判据，与解析模型逐点等价）。
- 内核只认签名。

### 遮挡体集合的口径（来自 zy-lwd 的 occlusion.py）

`occlusion.py:13-53` 的遮挡判据是「目标自身的占据体素到线段距离 < ETA=0.05」，墙、家具、面板都不是遮挡体。故：

- 黄金夹具的遮挡体集 = 占据体素中心 + 半径 0.05 的球，与解析判据逐点等价；两个后端用同一遮挡体集，退化对拍才是同题。
- 面板和墙默认不进遮挡体集（忠于解析模型）；应用要墙挡路，自己把墙加进 occluders。
- 腿端点在遮挡体表面上时的数值边角（ray_test 端点命中）由实现处理，记为实施注意点。

## 黄金夹具细节（D12）

- 场景数据全部 vendor：面板中心、AP/UE/ROI 坐标、224 值相位表、遮挡掩码口径。
- 掩码口径：AP 到 IRS 链路不乘遮挡掩码（`signal_y_batch`，`data_ch4.py:170`），其余链路按 `data_ch4` 的 V 口径。这是论文条件缓存（`_build_cond_cache.py:58`）的口径。
- 对拍层：链路矩阵层 + `H_s` `[12,12]` 层。
- 容差：相对误差上界 1e-4 为硬门。依据：complex64 ε≈6e-8（约 7 位十进制），4096 项混号求和的期望误差约 `sqrt(N)·ε≈4e-6`，最坏包络 `N·ε≈2.5e-4`，1e-4 取两者之间；测试输出记录实际相对误差，漂移可见。不许调容差调到过。

## v2.1 终审修订（2026-11-29，全新 reviewer 终审后）

- **C1 外部掩码使用点校验（已修）**：`ExternalMaskProvider` 的掩码形状在 `_occluder_masks` 里按实际端点/阵元数校验，不符抛 `ValueError`；此前 numpy 广播会把该保留的链路静默置零。
- **C2 element_factor 语义（已修，spec 补遗）**：`PanelSpec.element_factor` 按腿按（端点, 阵元）对求值，入参 `k_in = (to-from)/d`（入射传播方向）与 `k_out = -k_in`（重新辐射方向），可向量化（收 `[...,3]` 数组，返回广播到成对形状的数组）；默认 `None` 即各向同性、不改变信道。此前参数被验证存储但从不消费（静默无效），现由两个后端消费。
- **I1 mesh 遮挡体与 build_scene（裁定：延至 v1.1）**：spec 的遮挡体集合写过「球或网格」，计划的 Task 9 只规定了球。终审认定这是未 ledger 的交付缺口。裁定：v1 只交付球遮挡体（`Sphere`）+ 外部掩码；mesh 遮挡体（墙/家具）与 `build_scene`/`add_ris_panel` 场景 helper 延至 v1.1。理由：(a) 已验收的遮挡体口径规定面板与墙默认不进遮挡体集，面板入 sionna 场景的语义与该口径冲突；(b) mesh 的公开接口（文件路径？内存三角形？）spec 未定义，在修复 pass 里凭空定义新公开 API 比推迟更糟；(c) 需要墙遮挡的应用可按 provider 协议自付 20 行实现，协议即缝。代价：要墙遮挡的应用等 v1.1 或自建 provider。**v1.1 已交付（2026-11-29）**：`Mesh` 遮挡体（`occlusion.py`）+ `RayTestProvider` 球/网格混合场景 + `add_ris_panel`/`build_scene`（`scene.py`）+ `examples/sionna_scene_demo.py`；mesh 仅 sionna 后端可用，自由空间后端拒 `Mesh` 并指向 `ExternalMaskProvider`（D9 能力不对称的延续）。
- **I2 边界共轭（已修，见 D13 事实修正）**：`non_ris_paths` 增 `convention` 参数（`"sionna"` 原样 / `"module"` 转 `a·e^{+j2πfτ}`），并有 LOS 对拍测试钉死符号与 `1/(4π)` 标定常数。
- **I3 非零帧对拍（已修）**：黄金夹具增 `expected_H_t1`（帧 1，首个非零帧）；帧 0 全零时 `e^{+iφ}` 与 `e^{-iφ}` 不可区分，符号约定此前无对拍。共轭变体误差 2.7e+02，测试有牙齿。spec/plan 中 `h_rx^H Φ h_tx`（暗含共轭）的错误表述已改为无共轭形式（与参考管线 `data_ch4` 的 `th=exp(1j*phi)` 一致）。
- **I4 近似单位法向（已修）**：`np.isclose(norm,1)`（rtol 1e-5）接受后按单位向量归一化使用，第二根面内轴不再被静默缩放。

## 已知不一致（zy-lwd 侧，非模块问题，记录备查）

`signal_y:121` 给 A_R 乘了 `V["A_R"]`，`signal_y_batch:170` 不乘且注释声称「与逐样本版一致」。建论文条件缓存的是 `signal_y_batch`，故以它为准；`signal_y` 路径建议用户回头核查是否为 bug。

## 留给实施者的决定

- repo 名与位置（建议 `C:\ai-workspace\kimi\sionna-ris`，实施时定）
- `PanelSpec` 姿态表示（normal + in-plane 轴 / 旋转矩阵 / 四顶点）
- sionna-rt 中面板遮挡体的 shape 组织与 `ray_test` 调用方式（实现时核对 API）
- 文档语言（中文优先，README 英中双语）
- 打包与 CI 细节

## 验证口径

- `pytest`：黄金夹具 + 属性测试 + 退化对拍全绿
- `pylint --rcfile=pylintrc`：10.00/10
- zy-lwd 适配 example 跑通：80 维条件缓存换源（应用层 smoke test）
