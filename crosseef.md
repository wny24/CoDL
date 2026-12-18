# 数据增广与 CrossEEF v5.9 Retargeting 简要统计

## 一、各细分文件夹数据说明

| 文件夹 | 内容说明 | `CanSortDual` | `Handover` | `LaptopCleanup` | `LiftTray` | 合计 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `data_source/<Task>/` | 原始 `xarm7_g2_gripper` 演示数据（含图像，19.3 GB） | 5 | 5 | 5 | 5 | **20** |
| `data_source_aug/<Task>/` | 扩增后 `xarm7_g2_gripper` 数据（原 5 条软链接 + 25 条新增纯状态，100% 物理验证通过，18.7 MB） | 30 | 30 | 30 | 30 | **120** |
| `data_retarget/<Task>/` | 原始 20 条转换的 `xarm7_xhand` 数据（含成功与失败，8.7 MB） | 5（4 成功） | 5（5 成功） | 5（5 成功） | 5（3 成功） | **20（17 成功）** |
| `data_retarget_aug/<Task>/` | 扩增 120 条转换并**删除失败项后保留**的 `xarm7_xhand` 成功数据（100% 物理验证通过，36 MB） | 22 | 27 | 18 | 13 | **80** |

---

## 二、各阶段转换成功率

| 任务 (`env_id`) | 阶段一：G2 增广通过率（新增 25 条） | 阶段二：XHand Retargeting 成功率（30 条） | 终态成功 (`final_success`) |
| :--- | :---: | :---: | :---: |
| `Handover` (`BimanualTransport`) | 25 / 30 (**83.3%**) | **27 / 30 (90.0%)** | 27 / 30 (90.0%) |
| `CanSortDual` (`BimanualCanSortDual`) | 25 / 77 (**32.5%**) | **22 / 30 (73.3%)** | 21 / 30 (70.0%) |
| `LaptopCleanup` (`BimanualLaptopCleanup`) | 25 / 36 (**69.4%**) | **18 / 30 (60.0%)** | 17 / 30 (56.7%) |
| `LiftTray` (`BimanualLiftTray`) | 25 / 27 (**92.6%**) | **13 / 30 (43.3%)** | 9 / 30 (30.0%) |
| **合计** | **100 / 170 (58.8%)** | **80 / 120 (66.7%)** | **74 / 120 (61.7%)** |

---

## 三、数据增广（Aug）方法简要说明

采用 MimicGen 风格的**分阶段物体中心 SE(3) 重映射 + SAPIEN Pinocchio IK + 物理仿真门控**（脚本：`uni_robo_agent/augment_g2_demos.py`）：

1. **新场景采样与模板匹配**：调用官方 `env.reset(seed=k)` 采样全新随机物体初始位姿，按关键物体初位欧氏距离选取最近的原始模板（`seed0~4` 中依次尝试前 3 近）。
2. **分阶段 SE(3) 轨迹重映射**：固定夹爪开合动作不变，对双臂 `link7` 做 FK 后按任务阶段平滑叠加物体位姿增量，再经 C++ Pinocchio CLIK 求解 7-DOF 臂部关节：
   - `CanSortDual`：在抓取及物体实际抬起（`t_lift`）段对齐新红/蓝罐位置，搬运至固定盒时平滑回归单位变换 `I`。
   - `Handover`：左臂抓取抬起段对齐新 `payload`，移向中心交接点回归 `I`；右臂接物后平滑对齐新 `target_bin`。
   - `LaptopCleanup`：左臂对齐新 `laptop` 合盖；右臂前推段对齐新 `mouse`，中段抬手回落后平滑过渡至新 `laptop` 完成 `-Y` 推铲。
   - `LiftTray`：双臂在抓柄前同步对齐新 `pot` 位置并全程保持至抬起。
3. **物理回放筛选**：在无头 SAPIEN（PD 控制）中完整开环回放，仅保留 `success=True` 且 `final_success=True` 的轨迹，以纯状态 HDF5（不含未压缩图像）存入 `data_source_aug/<Task>/`。

---

## 四、回放数据指令（`uv`）

### 1. SAPIEN 窗口回放单条 XHand 轨迹

`data_retarget/` 与 `data_retarget_aug/` 中每条轨迹均配有 `.metadata.json`，会自动识别任务、seed 和 `xarm7_xhand` 机器人，直接传入 `.hdf5` 路径即可（建议带 `--skip-privileged-init` 以按官方 `seed` 洁净初始化场景）：

```bash
# Handover 示例
uv run python scripts/visualization/replay_hdf5.py \
  uni_robo_agent/data_retarget_aug/Handover/Handover_seed0_xhand.hdf5 \
  --skip-privileged-init

# CanSortDual 示例（2 倍速）
uv run python scripts/visualization/replay_hdf5.py \
  uni_robo_agent/data_retarget_aug/CanSortDual/CanSortDual_seed8_xhand.hdf5 \
  --skip-privileged-init --speed 2.0

# 导出 MP4 视频（无窗口离屏渲染）
uv run python scripts/visualization/replay_hdf5.py \
  uni_robo_agent/data_retarget_aug/LaptopCleanup/LaptopCleanup_seed0_xhand.hdf5 \
  --skip-privileged-init --video replay_laptop_seed0.mp4
```

### 2. Viser 网页端同步对比 G2 源轨迹与 XHand 目标轨迹

启动后在浏览器打开 `http://localhost:8090`（若端口占用会自动顺延至 `8091`），可在下拉框切换全部 80 对成功轨迹：

```bash
# 查看扩增后的 80 对成功轨迹
uv run python uni_robo_agent/view_retarget_viser.py \
  --source-dir uni_robo_agent/data_source_aug \
  --retarget-dir uni_robo_agent/data_retarget_aug \
  --host 0.0.0.0 --port 8090

# 查看原始 20 对轨迹
uv run python uni_robo_agent/view_retarget_viser.py \
  --source-dir uni_robo_agent/data_source \
  --retarget-dir uni_robo_agent/data_retarget \
  --host 0.0.0.0 --port 8090
```
