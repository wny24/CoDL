# Astra 特权数据采集：封装架构与工作机制

> 本文档说明 `junlin` 分支中 `scripts/collect/` 特权数据采集管线的**具体封装层次**、**函数如何提供给 Astra（Codex CLI）**、以及**开发阶段与批量采集阶段的运行机制**。

---

## 一、核心结论：Harness 在哪里？

特权采集管线（`scripts/collect/gen_*.py`）**没有走 `uni-robot-agent` 的机器人 MCP Harness**，也**不是 Codex 在线实时控制机械臂**。它使用的 Harness 是 **Codex CLI 自带的通用编程 Agent Harness（读文件 / 写文件 / 跑终端）**：

| 方式 | 是否走 `uni-robot-agent` MCP Harness | 采数据时 AI 是否在线控机械臂 | 感知来源 |
|---|:---:|:---:|---|
| **Direct 在线模式** | 是（全链路） | 是（每步看图发 MCP 指令） | 纯相机 RGB-D |
| **`code_as_policy` 在线模式** | 是（全链路） | 是（现场看图写临时脚本走 MCP） | 纯相机 RGB-D |
| **特权采集 (`scripts/collect/gen_*.py`)** | **否**（只复用底层 3 个模块） | **否**（AI 只在开发阶段写脚本，采集时零 AI） | 仿真特权真值 |

---

## 二、具体封装过程（三层结构）

封装的核心文件是 [scripts/collect/common.py](file:///home/wny24/CoDL/uni-robot-agent/scripts/collect/common.py)。整个封装自底向上分为三层：

```mermaid
flowchart TD
    subgraph L1["第 1 层：复用 uni_robot_agent/integrations/crosseef/ 底层模块"]
        T["tasks.native_episode()\n按 task + seed 启动 SAPIEN 环境"]
        IK["adapter._ik_candidate() / _IkRejected\nPinocchio IK 求解与关节限位校验"]
        REC["recorder.TrajectoryRecorder\n同步录制 3 视角图像 + 动作 -> trajectory.hdf5"]
    end

    subgraph L2["第 2 层：scripts/collect/common.py 封装为标准 Python API"]
        HELP["姿态辅助函数\nquat_from_axes / side_grasp_quat / top_down_quat"]
        RUN["PrivilegedRunner 类\nprivileged / tcp_pose / solve_arm_ik\nmove_tcp / move_both_tcp / set_gripper / hold / check_success / finalize"]
        EVT["_event() 装饰追踪\ninspect.stack() 自动记录调用行号与阶段摘要"]
    end

    subgraph L3["第 3 层：通过 Codex CLI 编程 Harness 暴露给 Astra"]
        CODEX["Codex CLI（仅提供 读文件 / 改文件 / 跑Bash）\nAstra 直接阅读 common.py 源码并 import 调用"]
        GEN["4 个固化采集脚本 (scripts/collect/gen_*.py)\ngen_can_sort / gen_lift_tray / gen_handover / gen_laptop_cleanup"]
    end

    T --> RUN
    IK --> RUN
    REC --> RUN
    HELP --> GEN
    RUN --> GEN
    EVT -.-> REC
    L2 -->|"普通 Python 模块，无需 MCP 包装"| CODEX
    CODEX -->|"编写 + 运行 + 5/5 回放调试 -> 定稿"| GEN
```

### 2.1 第 1 层：底层复用（绕开 MCP，直连仿真）
`common.py` 直接 `import` 了 `crosseef` 集成里的 3 个底层组件，完全跳过 `session.py`、HTTP 服务和 MCP 工具调度：
- `native_episode(task_name, seed, max_steps, render)`：初始化 SAPIEN 3 场景并 `reset(seed)`；
- `_ik_candidate` / `_IkRejected`：调用 Pinocchio 求解 7 轴关节角并校验关节限位；
- `TrajectoryRecorder`：托管 `env.step(action)`，同步采集 3 视角 RGB 图像并导出 `trajectory.hdf5`。

### 2.2 第 2 层：`common.py` 封装给脚本调用的 API
1. **姿态构造辅助函数**（屏蔽四元数与坐标系计算细节）：
   - `quat_from_axes(x_axis, y_axis, z_axis)`：由三轴世界方向构造 `wxyz` 四元数；
   - `side_grasp_quat(approach_dir, pad_axis_hint)`：让 TCP `+Z` 沿接近方向，并将夹爪 pad 连线（局部 `Y`）投影到垂直平面；
   - `top_down_quat(pad_yaw)`：竖直向下抓取姿态。
2. **`PrivilegedRunner` 状态读取与控制原语**：
   - **特权与状态读取**：`privileged()`（调用 `env.get_privileged_info()` 返回物体精确 3D 位姿、铰链角、接触状态）、`tcp_pose(side)`、`check_success()`；
   - **多初值 IK 求解**：`solve_arm_ik(side, pos, quat_wxyz)` 依次尝试 `[q0, current, neutral, middle]` 四个初值调用 `_ik_candidate`，避开奇异点；
   - **限幅物理步进 (`_tick`)**：单步关节变化限幅 `max_joint_step = 0.10 rad`，夹爪开合限速 `±0.10/tick`，经 `agent.policy_action_from_physical()` 转为原生 PD 动作后交给 `recorder.step()` 执行；
   - **高层移动/夹爪接口**：`move_tcp()`、`move_both_tcp()`、`set_gripper()`、`hold()`（均内置收敛判断 `pos_tol` / `rot_tol` / `opening` 误差），以及 `finalize()` 落盘 `.hdf5`；
   - **脚本行号追踪 (`_event`)**：利用 `inspect.stack()` 自动记录每个动作对应的采集脚本行号与 `stage`/`summary`，便于后续回放与可视化对齐。

### 2.3 第 3 层：如何提供给 Astra（为什么不需要 MCP Harness）
`common.py` 中的类与函数**没有注册成任何 MCP Tool**，而是以**普通本地 Python 库**的形式存在：
1. **读文件**：Astra 通过 Codex CLI 的文件读取能力直接阅读 `common.py` 的函数签名、docstring 和任务源码；
2. **写文件**：Astra 在 `scripts/collect/gen_*.py` 中直接 `from common import PrivilegedRunner, side_grasp_quat` 编写各任务的抓取与质检逻辑；
3. **跑终端闭环调试**：Astra 执行 `python scripts/collect/gen_*.py` 与 `scripts/validation/replay_verify_hdf5.py`，根据报错、物理指标和渲染图反复修改脚本，直到在多个 `seed` 上稳定通过 **5/5 严格回放验证** 后定稿。

---

## 三、两阶段运行机制（开发 vs 批量采集）

### 3.1 开发阶段（Astra 闭环写脚本 → 固化）

```mermaid
flowchart LR
    A["任务目标\n(5/5 严格回放通过)"] --> B["Astra (Codex CLI)\n编写/修改 scripts/collect/gen_*.py"]
    B --> C["本地运行 SAPIEN 仿真\n+ replay_verify_hdf5.py"]
    C --> D{"5/5 回放\n全部通过?"}
    D -- "否: 夹空 / 弹飞 / 倾斜" --> E["查看报错日志与物理指标\n修正抓取深度、预紧或路径"]
    E --> B
    D -- "是" --> F["定稿提交 Git\n固化为脚本 gen_*.py"]
```

### 3.2 批量采集阶段（零 AI，纯 Python 带状态闭环）

定稿后批量采数据时**不再调用任何 LLM**，脚本根据新 `seed`（`env.reset(seed)` 随机化桌面物体 `(x, y)` 与偏航角）动态算路径并自带物理闭环检查：

```mermaid
flowchart TD
    S["输入种子 seed (如 0..49)"] --> R["env.reset(seed)\n随机化物体位置与偏航角"]
    R --> P["runner.privileged()\n读取物体精确 3D 位姿"]
    P --> G["动态计算预抓取 / 抓取 / 搬运 / 放置位姿"]
    G --> M["move_tcp / set_gripper\n原生 Pinocchio IK + PD 步进"]
    M --> C{"代码内置实时质检\n(到位 / 倾斜角 / 接触 / 试抬)"}
    C -- "未通过" --> T["切换下一组抓取参数重试"]
    T --> R
    C -- "通过" --> REC["开启 3 视角渲染录制\n输出 trajectory.hdf5"]
    REC --> V["replay_verify_hdf5.py\n干净环境严格回放验证"]
```

### 3.3 调试中沉淀的 3 条关键物理经验
- **`link_tcp` 比真实指垫中心超前 `3.4 cm`**：抓取时需沿接近 `+Z` 轴多伸过物体中心 `3–3.5 cm`，避免指尖擦边夹空；
- **50 mm 刚性圆柱罐避免直接 `gripper = 0.0`**：先预合 `0.55` 再以 `0.48–0.52` 轻预紧夹稳，防止弹飞；G2 满张开指间距约 `92 mm`；
- **`LaptopCleanup` 先合盖再放鼠标**：先将屏幕合平（`laptop_screen_qpos < -1.75`），再放置鼠标到盖面上。

---

## 四、本地批量采集与回放校验命令

```bash
cd /home/wny24/CoDL/uni-robot-agent
PY=/home/wny24/CoDL/.runtime-cache/crosseef-venv/bin/python

# 零 API 成本批量生成 3 视角 HDF5 轨迹
"$PY" scripts/collect/gen_can_sort.py       --seeds 0 1 2 3 4 --output-dir ../datasets/CanSortDual
"$PY" scripts/collect/gen_lift_tray.py      --seeds 0 1 2 3 4 --output-dir ../datasets/LiftTray
"$PY" scripts/collect/gen_handover.py       --seeds 0 1 2 3 4 --output-dir ../datasets/Handover
"$PY" scripts/collect/gen_laptop_cleanup.py --seeds 0 1 2 3 4 --output-dir ../datasets/LaptopCleanup

# 严格回放验证录制的 HDF5
"$PY" scripts/validation/replay_verify_hdf5.py ../datasets/CanSortDual/CanSortDual_seed0.hdf5
```
