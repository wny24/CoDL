# CoDL 特权数据采集管线、固化策略与相关范式说明

> 本文档整理了 `origin/junlin` 分支（`YangJL2003`）引入的特权轨迹采集管线、固化策略代码结构、`seed` 随机化机制，以及该流程与原版 *Code as Policies*、*PyRUA-DataFarm* 的关系和 CoDL 论文定位。

---

## 一、`origin/junlin` 分支核心改动总览

`origin/junlin` 分支（最新提交 `2fdb3c9`）围绕 SAPIEN 3 四任务数据采集与展示完成了四块核心工作：

1. **4 任务特权数据采集器（`scripts/collect/`）**
   - `scripts/collect/common.py`：封装 `PrivilegedRunner`，通过 `env.get_privileged_info()` 直接读取仿真物体/箱子精确 3D 位姿、铰链角与指垫接触状态，并提供 `side_grasp_quat()`、`top_down_quat()`、`move_tcp()`、`move_both_tcp()`、`set_gripper()` 等接口（底层仍走原生 Pinocchio IK + PD 物理控制）。
   - 4 个确定性采集脚本（均通过 **5/5 严格回放验证**）：
     - `scripts/collect/gen_can_sort.py`
     - `scripts/collect/gen_lift_tray.py`
     - `scripts/collect/gen_handover.py`
     - `scripts/collect/gen_laptop_cleanup.py`
2. **统一 3 视角 HDF5 录制与严格回放验证**
   - `uni_robot_agent/integrations/crosseef/recorder.py`（`TrajectoryRecorder`）：接入 `server.py` / `adapter.py`，无论 Direct Agent 还是特权采集器，均默认同步录制 3 视角图像与动作到 `trajectory.hdf5`。
   - `scripts/validation/replay_verify_hdf5.py`：将录制的 `.hdf5` 动作放回干净环境严格回放校验。
3. **3 条关键物理经验与工程修复**（同步写入 `SKILL.md` 和 `tasks.py`）
   - **`link_tcp` 比真实指垫中心超前 `3.4 cm`**：`link_tcp` 在夹爪基座 `+Z = 0.172 m`，而指垫中心在 `+Z = 0.130–0.143 m`，抓取时需沿接近方向 `+Z` 多伸过物体中心 `3–3.5 cm`，否则仅指尖擦边夹空。
   - **刚性 50 mm 圆柱罐不能直接 `gripper = 0.0`**：猛夹易把罐子弹向侧面；应先预合到 `0.55`，再以 `0.48–0.52` 轻预紧夹稳。此外 G2 满张开指间距约 `92 mm`。
   - **`LaptopCleanup` 顺序修正**：先彻底合上笔记本屏幕，再把鼠标放到合上的盖子上。
   - **工程修复**：`services/http.py` 关闭 HTTP keep-alive（`max_keepalive_connections=0`）；`agents/codex/agent.py` 支持 `UNI_ROBOT_AGENT_CODEX_BIN`；合入上游 `Open-RUA/uni-robot-agent` 至 `5a5c746`。
4. **可视化视频渲染与 Showcase 网页生成器（`scripts/visualization/`）**
   - `extract_direct_timeline.py`、`render_annotated_video.py`、`build_showcase_page.py`：生成带同步代码/推理字幕的 3 视角演示视频与绿白极简风 HTML Showcase 页面。

> **AI 研发溯源（Git 提交记录）**：核心 SAPIEN 修复、HDF5 管线与特权采集脚本由 **Astra**（Codex CLI，见 `04ad70f` / `ff2b15b`）闭环调试完成；可视化渲染器与 Showcase 页面由 **Claude Opus**（见 `f07ccdd`）开发。

---

## 二、两阶段工作机制（开发 vs 批量采集）

### 2.1 开发阶段：Coding Agent 闭环写代码并固化

```mermaid
flowchart LR
    A["人类给定任务目标\n(如 CanSortDual 5/5 严格回放)"] --> B["编码 AI (Astra / Codex)\n编写或修改 scripts/collect/gen_*.py"]
    B --> C["本地运行 SAPIEN 仿真\n并跑 replay_verify_hdf5.py"]
    C --> D{"5/5 回放\n全部通过?"}
    D -- "否: 报错 / 弹飞 / 夹空 / 倾斜" --> E["查报错日志、物理指标与渲染图\n定位物理根因并调参"]
    E --> B
    D -- "是: 稳定通过" --> F["定稿提交到 Git\n凝固为可复用脚本 gen_*.py"]
```

### 2.2 批量采集阶段：零 AI，纯 Python 带物理反馈闭环

```mermaid
flowchart TD
    S["输入新种子 seed (如 0, 1, 2, ..., 49)"] --> R["env.reset(seed)\n随机化桌面物体位置与偏航角"]
    R --> P["PrivilegedRunner.privileged()\n读取物体与箱子的精确 3D 位姿"]
    P --> G["按当前物体实时坐标\n动态计算预抓取 / 抓取 / 搬运 / 放置路径"]
    G --> M["move_tcp / set_gripper\n走原生 Pinocchio IK + PD 物理步进"]
    M --> C{"代码内置实时质检\n(到位? 罐子歪<=8°? 指垫接触? 落框?)"}
    C -- "未通过" --> T["for 循环自动切换下一组\n抓取深度 / 预紧参数重试"]
    T --> R
    C -- "通过" --> REC["开启 3 视角相机渲染录制\n保存 trajectory.hdf5"]
    REC --> V["replay_verify_hdf5.py\n干净环境严格回放校验"]
```

### 2.3 在线 Agent 与离线特权脚本采集对比

```mermaid
flowchart LR
    subgraph Online["在线 Direct / Code-as-Policy Agent"]
        O1["看相机图 RGB-D"] --> O2["每步调 LLM 推理 (~18s/轮)"] --> O3["发 move / grasp"] --> O1
    end

    subgraph Offline["Junlin 特权脚本采集 (gen_*.py)"]
        F1["读仿真特权坐标 (毫秒级)"] --> F2["纯 Python 算路径 + 校验 (无 LLM)"] --> F3["发 IK/PD 动作并录 HDF5"] --> F1
    end
```

---

## 三、固化策略代码结构示例（`gen_lift_tray.py`）

以最简洁的 `scripts/collect/gen_lift_tray.py`（119 行）为例，核心结构如下：

```python
def lift_tray(runner: PrivilegedRunner) -> None:
    # 1. 张开双臂夹爪
    runner.set_gripper("both", 0.85, steps=10, stage="Open grippers", ...)

    # 2. 读取当前 seed 的特权状态（托盘实时 3D 位置与四元数，不写死坐标）
    pot, quat = runner.privileged()["objects"]["pot"]
    rotation = Rotation.from_quat(np.roll(quat, -1))

    # 3. 相对托盘实时位姿，动态计算左右把手抓取点与朝向
    yaw = np.deg2rad(75)
    local_bars = [[-0.04, 0.31, 0.04], [-0.04, -0.31, 0.04]]
    bars = pot + rotation.apply(local_bars)
    order = np.argsort(bars[:, 1])  # 左臂负责 Y 负侧，右臂负责 Y 正侧
    approach = rotation.apply([[np.cos(yaw), -np.sin(yaw), 0],
                               [np.cos(yaw),  np.sin(yaw), 0]])[order]
    grasp = bars[order] + 0.055 * approach
    grasp_quats = np.array([side_grasp_quat(v, [0, 0, sign])
                            for v, sign in zip(approach, (1, -1))])

    # 4. 位置线性插值 + 四元数 SLERP，分 4 阶段接近；每段后检测托盘是否被碰移位 (>1.5cm)
    for target, quats, ticks, settle, stage, summary in stages:
        move(target, quats, ticks, settle, stage, summary)
        tray, _ = runner.privileged()["objects"]["pot"]
        if np.linalg.norm(tray - pot) > 0.015:
            return

    # 5. 留出 20mm 把手间距闭合 (0.19) + 小幅试抬 3.2cm 验证抓稳后再抬高 9cm
    runner.set_gripper("both", 0.19, steps=19, stage="Grasp handles", ...)
    move(grasp + [0, 0, 0.032], grasp_quats, 18, 6, "Lift clear", ...)
    runner.hold(8, stage="Steady tray", ...)

    raised, _ = runner.privileged()["objects"]["pot"]
    if raised[2] - pot[2] >= 0.016:
        move(grasp + [0, 0, 0.09], grasp_quats, 24, 6, "Raise tray", ...)
```

---

## 四、`seed` 环境随机化机制

底层位于 `cross_eef_sim/envs/base.py`（`np.random.seed(seed)`）与 `cross_eef_sim/utils/placement.py`（`UniformRandomSampler`）：

- **随 `seed` 随机化**：桌面可动物体与目标框的初始 **`(x, y)` 位置** 与 **绕 Z 轴偏航角（yaw）**。
- **固定不变**：双臂基座与初始姿态、相机位姿与内参、桌面高度、材质、光照与物体尺寸。
- **用途**：同一 `seed` 保证确定性回放验证；切换不同 `seed`（如 `0..49`）用于批量采集多样化摆放位置的轨迹。

---

## 五、与 *Code as Policies* 及 *PyRUA-DataFarm* 的概念辨析

### 5.1 核心参考论文
- ***Code as Policies***（Google Robotics, ICRA 2023）：*Code as Policies: Language Model Programs for Embodied Control* — https://arxiv.org/abs/2209.07753 ｜ https://code-as-policies.github.io/
- ***PyRUA-DataFarm***（DAGroup-PKU）：*PyRUA-DataFarm: LLM Agent as a Cost-Efficient Teleoperator for Real-Ready Robot Data* — https://arxiv.org/abs/2611.05320（代码见 `DAGroup-PKU/PyRUA-Lean`）
- ***uni-robot-agent***（本项目基座）：*Democratizing Robot-Use Agents: A Unified Harness with Open Models*（`arXiv:2611.01560`），框架内实现见 `docs/code-as-policy.md`。

### 5.2 三者范式对比

| 维度 | 原版 *Code as Policies* | *PyRUA-DataFarm* | `junlin` 特权采集管线 (`gen_*.py`) |
|---|---|---|---|
| **核心思想** | 用可执行代码表达机器人策略（LMP） | Coding Agent 自动重建仿真、写专家控制器与裁判，配合视频渲染批量造真机可用数据 | Coding Agent 闭环写出并固化 4 任务特权采集脚本，批量生成 3 视角 `.hdf5` |
| **生成时机** | 在线单次/少样本现场生成 | 离线 Coding Agent 迭代调试并经独立质检 | 离线 Coding Agent（Astra）迭代调试并经 5/5 回放质检 |
| **感知来源** | 视觉感知 API（RGB-D / 检测器） | 仿真特权状态 + 视频生成模型渲染 | 仿真特权状态（`env.get_privileged_info()`） |
| **最终目标** | 直接用于在线泛化控制 | 替代人工遥操作低成本批量产数据 | 为 CoDL Stage 2/3 提供高质量夹爪演示数据底座 |

### 5.3 对 CoDL 论文的定位与后续创新空间
当前 `junlin` 管线存在 3 个明确边界（也是 CoDL 论文可以切入的核心贡献）：
1. **依赖仿真特权真值**：适用于仿真数据引擎，不可直接零样本部署真机；
2. **绑定单任务几何先验**：每换新任务需重新调试脚本；
3. **缺少闭环数据治理**：固定脚本产出的轨迹偏模板化、多样性有限，尚未接入 **Stage 2 跨构型重定向** 与 **Stage 3 策略失败反馈** 来指导 Agent 迭代采集分布（覆盖度、接触清晰度、失败恢复样本）。

---

## 六、本地切换与批量采集命令速查

```bash
# 1. 切换到 junlin 分支（保留本地 main 不受影响）
cd /home/wny24/CoDL/uni-robot-agent
git checkout -b junlin origin/junlin

# 2. 使用本机 SAPIEN 运行时零 API 成本批量生成 3 视角 HDF5 轨迹
PY=/home/wny24/CoDL/.runtime-cache/crosseef-venv/bin/python
"$PY" scripts/collect/gen_can_sort.py       --seeds 0 1 2 3 4 --output-dir ../datasets/CanSortDual
"$PY" scripts/collect/gen_lift_tray.py      --seeds 0 1 2 3 4 --output-dir ../datasets/LiftTray
"$PY" scripts/collect/gen_handover.py       --seeds 0 1 2 3 4 --output-dir ../datasets/Handover
"$PY" scripts/collect/gen_laptop_cleanup.py --seeds 0 1 2 3 4 --output-dir ../datasets/LaptopCleanup
```
