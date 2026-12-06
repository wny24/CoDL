# X-PAIR：从同构双臂示范学习未见异构末端组合策略

Learning unseen heterogeneous end-effector pair policies from homogeneous
bimanual demonstrations.

## 任务列表

USB 插拔
CPU 装载
螺丝批更换


## Setup

From the repository root (where `pyproject.toml` lives):

```bash
git submodule update --init --recursive
uv sync --extra all       # base sim + all features (training, teleop, viz)
```

Clone with `--recurse-submodules` on a fresh machine. The submodule command
above also repairs an existing checkout and installs the pinned `iei-xarm`
source tree used by X-Calib and real-hardware operation.

Individual extras for minimal installs:

```bash
uv sync                   # base sim environment only
uv sync --extra act       # + legacy real-video ACT dataset dependency
uv sync --extra teleop    # + Quest VR teleoperation deps
uv sync --extra learning  # + training/inference deps (einops, timm, scipy, etc.)
uv sync --extra viz       # + matplotlib for camera playback
```

Python 3.11 or 3.12 only (`>=3.11,<3.13` in pyproject.toml). NumPy is pinned to 1.x (required by SAPIEN). Rerun SDK conflicts with this pin — use a separate venv if needed.

The real-hardware stack deliberately has its own locked Python 3.10
environment because its checked-in XHand/XHandPro SDK wheels target CPython
3.10. Install and verify every hardware extra without enabling motion:

```bash
cd src/cross_eef_sim/learning/latent/X-Calib/iei-xarm
uv sync --all-extras
uv run python iei_xarm/scripts/inspect_setup.py --check-teleop-imports
uv run pytest -q
```

Commands that can move a robot remain fail-closed unless their explicit
`--enable-hardware` flag is supplied.

---

## Configuration

All training/eval scripts use YAML config files under `config/`. Override task or resume checkpoint via CLI:

```bash
uv run python scripts/train/train_act.py --config config/train/train_act.yaml
uv run python scripts/train/train_act.py --config config/train/train_act.yaml --resume checkpoints/act/xpair_canonical/best.pt
```

Shared hand lists live in [config/hands.yaml](config/hands.yaml).

Generated checkpoints, videos, evaluation summaries, and derived datasets are intentionally ignored by git. Train or regenerate them locally from the checked-in scripts and configs.

---

## 1. View the simulation environment

```bash
uv run python scripts/visualization/view_env.py --task BimanualCanSortDual
uv run python scripts/visualization/view_env.py --task BimanualBoxCleanup --no-robot
uv run python scripts/visualization/view_env.py --task BimanualBottleCapTwisting --ray-tracing
```

Available tasks: `BimanualBottleCapTwisting`, `BimanualBoxCleanup`, `BimanualCanSortDual`, `BimanualFruitPlate`, `BimanualLaptopCleanup`, `BimanualLiftTray`, `BimanualMicrowaveCleanup`, `BimanualMugStirring`, `BimanualThreePieceAssembly`, `BimanualTransport`.

Available robot assemblies: `xarm7_ability`, `xarm7_g2_gripper`, `xarm7_inspire`, `xarm7_panda_gripper`, `xarm7_unitree`, `xarm7_xhand`.

```bash
uv run python scripts/visualization/visualize_robots.py
uv run python scripts/visualization/visualize_robots.py --robot xarm7_xhand_right
uv run python scripts/visualization/visualize_robots.py --subset
```

Run random actions to test robot control:

```bash
uv run python scripts/visualization/demo_random_action.py --task BimanualCanSortDual
uv run python scripts/visualization/demo_random_action.py --task all --steps 200 --action-mode smooth
uv run python scripts/visualization/demo_random_action_eef.py --robot xarm7_panda_gripper
uv run python scripts/visualization/demo_random_action_eef.py --robot xarm7_g2_gripper --eef-mode oscillate
```

---

## 2. Teleoperation and data collection

Pipeline: **Quest browser + Vuer** → WebSocket → **uni-teleop** (hand retargeting) → **cross_eef_sim** (SAPIEN environment).

### Prerequisites

- Install `uni-teleop` alongside this repo:

  ```bash
  uv sync --extra all
  uv pip install -e ../uni-teleop
  ```

- PC and Quest on the same LAN. Find PC LAN IP (`ip a` or `hostname -I`).
- Open firewall for the Vuer WebSocket port (default **8012** TCP).
- Host must run the SAPIEN desktop viewer (local display or remote graphics).

### Start teleoperation

**Internet (ngrok):**

```bash
ngrok http 8012
# On Quest: open ngrok URL in Meta Quest Browser, enter VR, keep single tab.
# Pose: arms relaxed, palms down, fingertips forward.
```

**USB (ADB):**

```bash
adb devices
adb reverse tcp:8012 tcp:8012
# On Quest: open 127.0.0.1:8012 in browser, refresh, click button to start VR.
```

**Start the server:**

```bash
uv run python scripts/teleop/teleop_sim.py --task BimanualCanSortDual --controller kinematic
uv run python scripts/teleop/teleop_sim.py --task BimanualCanSortDual --controller pd
uv run python scripts/teleop/teleop_sim.py --task BimanualCanSortDual --controller pd --robot-combination xarm7_panda_gripper
```

**No headset** — replay a local Quest raw stream:

```bash
uv run python scripts/teleop/teleop_sim.py --controller pd --use-example-data --example-data-path data/quest_raw/example.pkl
```

### Record trajectory data

Data is saved to `data/teleop/<assembly>/<task>/` with timestamp naming. The assembly subfolder (e.g., `xarm7_ability`) records which robot/end-effector assembly was used during collection.

```bash
# Record one episode (auto-saved under data/teleop/xarm7_ability/<task>/)
uv run python scripts/teleop/teleop_collect.py --task BimanualCanSortDual --controller pd

# Collect with Panda grippers (auto-saved under data/teleop/xarm7_panda_gripper/<task>/)
uv run python scripts/teleop/teleop_collect.py --task BimanualCanSortDual --controller pd --robot-combination xarm7_panda_gripper

# Explicit output path
uv run python scripts/teleop/teleop_collect.py --output data/teleop/xarm7_ability/BimanualCanSortDual/run.hdf5
```

To finish collection: close the SAPIEN window, or press Ctrl+C once and wait for `Saved:`. Do not hammer Ctrl+C during save.

### Quest controllers + Wuji gloves + SAPIEN XHand

This path mirrors the real `iei-xarm` pipeline: Quest controllers drive relative
xArm7 wrist IK, while the Wuji glove publisher supplies both 12-DOF XHand targets
through `iei_glove_left` and `iei_glove_right`. It reuses the pinned `iei-xarm`
WebXR server, coordinate conversion, Pink solver, shared-memory reader, stale
hand-pose hold, and SDK joint definitions. `uni-teleop` is not required for this
input mode.

Start the glove publisher first:

```bash
cd ../robokit-internal
uv run examples/hand_retarget/publish_glove_shm.py \
  --hand xhand --side both --viser
```

Then start collection from this repository (the optional first argument is the
task; extra flags are forwarded to `teleop_collect.py`):

```bash
scripts/teleop/start_quest_wuji_sim_teleop.sh BimanualTransport
```

The launcher uses the homogeneous `xarm7_xhand` SAPIEN assembly, opens the local
Quest WebXR page through USB/ADB, records state/action plus global and wrist RGB,
and saves under `data/teleop/xhand/<task>/`. Close the viewer or press Ctrl+C once
to finalize. It passes `--force-save-current`, so a manually stopped episode is
kept even when the task success condition is false.

---

## 3. Trajectory visualization and processing

### Replay HDF5 in simulation

```bash
uv run python scripts/visualization/replay_hdf5.py data/teleop/xarm7_ability/BimanualCanSortDual/run.hdf5
uv run python scripts/visualization/replay_hdf5.py data/teleop/xarm7_ability/BimanualCanSortDual/run.hdf5 --speed 2.0
uv run python scripts/visualization/replay_hdf5.py data/teleop/xarm7_ability/BimanualCanSortDual/run.hdf5 --headless
uv run python scripts/visualization/replay_hdf5.py data/teleop/xarm7_ability/BimanualCanSortDual/run.hdf5 --video paper-assets/videos/replay/run.mp4 --video-speed 2.0
uv run python scripts/visualization/replay_hdf5.py data/teleop/xarm7_ability/BimanualCanSortDual/run.hdf5 --episode 1
```

### Play back stored camera streams

```bash
uv run python scripts/visualization/play_cameras.py data/teleop/xarm7_ability/BimanualCanSortDual/run.hdf5 --fps 15
uv run python scripts/visualization/play_cameras.py data/teleop/xarm7_ability/BimanualCanSortDual/run.hdf5 --episode 0 --start 100
```

Controls: Left/Right frame, Space auto-play, Home/End jump, Q/Escape quit.

### Export HDF5 RGB to video

```bash
uv run python scripts/visualization/hdf5_to_video.py data/teleop/xarm7_ability/BimanualCanSortDual/run.hdf5 --speed 3.0
uv run python scripts/visualization/hdf5_to_video.py data/teleop/xarm7_ability/BimanualCanSortDual/run.hdf5 --camera left_wrist -o paper-assets/videos/hdf5/left.mp4
uv run python scripts/visualization/hdf5_to_video.py data/teleop/xarm7_ability/BimanualCanSortDual/ -o paper-assets/videos/hdf5 --speed 2.0
```

### Visualize raw Quest data

```bash
uv run python scripts/visualization/visualize_quest_raw.py data/quest_raw/example.pkl
uv run python scripts/visualization/visualize_quest_raw.py data/quest_raw/example.pkl -o paper-assets/videos/quest/example.mp4 --fps 30
```

### Check trajectory quality

```bash
uv run python scripts/data/check_quality.py data/teleop/xarm7_ability/BimanualCanSortDual/
uv run python scripts/data/check_quality.py data/teleop/ --recursive
uv run python scripts/data/check_quality.py data/teleop/ --recursive --min-steps 100 --json-report eval_results/quality_report.json
```

### Preprocess / trim trajectories

```bash
uv run python scripts/data/cut_tail.py data/teleop/xarm7_ability/BimanualCanSortDual/
uv run python scripts/data/cut_tail.py data/teleop/xarm7_ability/BimanualCanSortDual/ --tail 300 --dry-run
uv run python scripts/data/cut_tail.py data/teleop/xarm7_ability/ --recursive
```

---

## 4. X-PAIR EEF interface

The maintained Method-v5.8-beta interface in
`src/cross_eef_sim/learning/encoders/cross_eef/` jointly encodes the registered
functional wrist pose and normalized EEF actuator qpos into one fixed 24-D
latent. Every morphology uses all 24 dimensions; there is no latent mask. Arm
qpos is never encoded and target-arm motion is produced later by real-time IK.
The production set is Ability, XHand, Unitree Dex3-1, Panda gripper, and G2
gripper, on both sides.

The current training configs are:

- `config/train/train_terminal_state_interface.yaml`: full unified wrist-and-in-hand training;
- `config/train/train_terminal_state_interface_v58_beta_smoke.yaml`: bounded 1000-step diagnostic run.

The frozen data, loss, mirror, and monitoring contract is documented in
[`METHOD_V5_8_BETA.md`](METHOD_V5_8_BETA.md).

The Method-v5.7 `train_eef_interface_stage1*.yaml` configurations remain for
reproduction. Method v5.8 derives the leakage-controlled terminal cache
`anchors_terminal_teacher.pt` from `anchors_real_xhand.pt`, then mixes it
with only the `source_origin=real` rows from `anchors_xcalib.pt`. X-Calib first
uses measured right arm+EEF qpos and the registered right assembly FK. It then
reflects the complete functional-wrist SE(3) across the arm-root `y=0` plane
and solves a fresh left-arm IK witness with the registered left assembly;
semantic in-hand qpos is copied unchanged. The source and target poses remain
in each arm's `link_base` frame and receive no random world-pose augmentation.
Teacher anchors retain their relative-pose sampling.
Both sources use the same six direct self/cross q/translation/rotation losses,
and their domain means are mixed at 90:10 teacher:X-Calib per step.

```bash
# Build the terminal-only teacher cache with purged temporal splits.
uv run --extra learning python scripts/data/repair_terminal_teacher_anchors.py \
  --overwrite

# Rebuild X-Calib anchors with right FK -> root mirror -> fresh left IK.
uv run --extra learning python scripts/data/build_xcalib_stage1_anchors.py \
  --overwrite

# Audit every raw capture and all cached right/left rows.
uv run --extra learning python scripts/data/audit_xcalib_bilateral_mapping.py

# Randomly inspect the exact cached right-measured and left-IK assemblies.
uv run --extra stage1-review python \
  scripts/visualization/visualize_xcalib_bilateral_viser.py --no-open

# Validate both pose-bearing pools and the resolved 90:10 contract.
uv run --extra learning python scripts/train/train_terminal_state_interface.py \
  --config config/train/train_terminal_state_interface.yaml \
  --device cuda --preflight-only

# Train from the teacher and rebuilt X-Calib pools. SwanLab cloud monitoring is
# required by the YAML and the run fails closed if it cannot initialize.
uv run --extra learning python scripts/train/train_terminal_state_interface.py \
  --config config/train/train_terminal_state_interface.yaml --device cuda \
  --init-checkpoint checkpoints/terminal_state_interface/initialization/\
v58_legacy19_teacher90_xcalib10_seed43_best.pt

# Manual teacher tuning and replay.
uv run --extra stage1-review python scripts/visualization/tune_stage1_teacher_viser.py \
  --trajectory data/real/xhand-xhand/transport/episode_5.npz --time-s 8.0

# Replay both original arm+EEF trajectories and overlay the decoded+IK target
# at the selected source-side root in Rerun. Select the demo/EEFs in the YAML.
bash scripts/visualization/run_stage1_npz_decode_rerun.sh

# Retarget an NPZ demo and replay it as a real-time SAPIEN physics rollout.
# Edit config/eval/replay_stage1_npz_rollout.yaml to select either EEF.
bash scripts/visualization/run_stage1_npz_rollout.sh
```

The rollout YAML contains the complete input, checkpoint, EEF, IK, viewer, and
output configuration. Arguments appended to the bash command override YAML
values for one run without editing the file.

The trainer emits `interface_release_candidate.yaml`, which hash-locks the
checkpoint, geometry, EEF allowlist, architecture, and validation report. It is
fail-closed with `stage3_ready: false` until explicitly reviewed.
It also records separate reconstruction and latent policy-readiness gates.

## 5. X-PAIR ACT backbone

The maintained ACT entry point accepts only `xpair_terminal_latent_cache`
schema 3. Its observation is the left and right current terminal latents
(24+24=48), and its action is the left and right future terminal latents
(24+24=48). The backbone represents the two sides as separate tokens. There is
no arm qpos, wrist-delta block, in-hand block, or morphology mask in ACT.
The cache keeps EEF identities as audit-only metadata, and the loss also
supervises temporal latent increments inside each action chunk.

```bash
uv run python scripts/train/train_act.py --config config/train/train_act.yaml
```

The command fails before loading data unless the interface release is approved,
the dataset carries the exact interface-checkpoint SHA-256, and its tensor
schema is exactly 48 -> 48. Historical raw-joint ACT is isolated at
`scripts/legacy/train_native_act.py` and cannot be selected by the main entry.

## 6. Policy evaluation

### ACT policy evaluation

```bash
uv run python scripts/eval/eval_act.py \
  --config config/train/train_act.yaml \
  --checkpoint checkpoints/act/xpair_terminal_latent/best.pt
```

This is a hash-locked offline canonical-action evaluation. The historical
native-joint simulator evaluator is isolated at
`scripts/legacy/eval_native_act.py`.

### Evaluate hand retargeting

```bash
uv run python scripts/smoke/hand_retarget.py
uv run python scripts/smoke/hand_retarget.py --use-example-data --example-data-path data/quest_raw/example.pkl --quality
```

---

## 7. Data augmentation

Generate additional training trajectories from seed demos (MimicGen-style):

```bash
# Progressive 6-round generation. Starts seed-near, then gradually expands
# toward workspace, edge, and light-OOD object distributions.
uv run python scripts/data/generate_augmented_demos.py \
    --config config/data/augment_demos.yaml

# Inspect the first progressive round without replaying or writing demos
uv run python scripts/data/generate_augmented_demos.py \
    --config config/data/augment_demos.yaml --dry-run --progressive-rounds 1

# Resume all configured progressive rounds
uv run python scripts/data/generate_augmented_demos.py \
    --config config/data/augment_demos.yaml --resume

# Use only the first N rounds while tuning the schedule
uv run python scripts/data/generate_augmented_demos.py \
    --config config/data/augment_demos.yaml --progressive-rounds 3

# Laptop cleanup uses a separate config with larger per-object pose randomness
uv run python scripts/data/generate_augmented_demos.py \
    --config config/data/augment_laptop_cleanup.yaml
```

Config: [config/data/augment_demos.yaml](config/data/augment_demos.yaml). Outputs are written
under `data/augmented/xarm7_ability/BimanualCanSortDual/progressive/<round>/`
with per-file `*.generation_manifest.json` diagnostics, per-round
`generation_summary.json` reports, and a top-level
`progressive_generation_summary.json`.
Laptop cleanup config: [config/data/augment_laptop_cleanup.yaml](config/data/augment_laptop_cleanup.yaml).

---

## 8. Smoke tests

```bash
uv run python scripts/smoke/privileged_info_dataset.py --task BimanualCanSortDual
```

---

## Output directory structure

```
checkpoints/
  act/xpair_canonical/     # Formal X-PAIR ACT checkpoints
  eef_interface_stage1/   # Hash-reviewed deterministic EEF interface
  latent/                  # Cross-embodiment VAE checkpoints

data/
  teleop/<assembly>/<task>/     # HDF5 trajectories grouped by robot assembly
  augmented/<assembly>/<task>/  # Augmented trajectories grouped by robot assembly

eval_results/              # Local evaluation metrics and intermediate outputs
paper-assets/              # Paper-facing figures, videos, plots, and presentation exports
```

---

## Directory overview

```
src/cross_eef_sim/
├── agents/          # Robot assembly definitions, URDF loading, mimic joints, controllers
├── data_generation/ # Stable public API for collection, HDF5, manifests, augmentation
├── data_augmentation/  # MimicGen-style augmentation (FK, IK, pose sampling, replay)
├── data_repair/     # Offline trajectory repair utilities
├── dataset/         # HDF5 I/O, metadata, privileged info
├── envs/            # SAPIEN environment factory + bimanual tasks
│   └── tasks/       # BoxCleanup, CanSort, LiftTray, Transport, etc.
├── learning/
│   ├── act/         # Unified terminal-latent 48-D observation / 48-D action ACT
│   ├── encoders/cross_eef/  # Unified wrist-and-in-hand terminal interface
│   ├── latent/      # Cross-embodiment FK, VAE autoencoders, IK solver, visualization
│   ├── latent_beta/ # Beta latent retargeting model
│   ├── refiner/     # Bidirectional diffusion repair, keynode flow, replay gates
│   ├── refiner_v2/  # Task-space refiner v2 schemas, events, and composition
│   └── utils/       # Normalizers, SwanLab helpers
├── objects/         # Mesh loading, primitives, composite object definitions
│   └── composite/   # Bin, box patterns, drawer, laptop, microwave, etc.
├── teleop/          # Quest→sim joint mapping, Vuer client wrappers
├── utils/           # Asset paths, placement helpers, robot listing
└── visualization/   # Shared replay/visualization helpers

config/
├── hands.yaml                # Shared hand name lists (all_hands, core_hands, etc.)
├── train/                    # Training configs
│   ├── train_act.yaml
│   ├── train_latent_beta.yaml
│   ├── train_bidiff_repair_*.yaml
│   └── train_keynode_flow_transport_ability_panda_raw.yaml
├── eval/                     # Evaluation configs
│   ├── eval_unitree_thumb.yaml
│   ├── eval_bidiff_repair_*.yaml
│   ├── eval_keynode_flow_*.yaml
│   └── eval_refiner_v2_*.yaml
├── data/                     # Data-generation and canonicalization configs
│   ├── augment_demos.yaml
│   ├── augment_laptop_cleanup.yaml
│   ├── augmentation_tasks/
│   └── canonicalize_refiner_v2_*.yaml
└── teleop/                   # Teleop runtime configs
    ├── teleop_sim.yaml
    └── teleop_collect.yaml

scripts/
├── train/
│   ├── train_act.py            # ACT behavior cloning
│   ├── build_beta_latent_teacher_cache.py
│   ├── merge_beta_latent_teacher_caches.py
│   ├── train_bidiff_repair.py
│   ├── train_keynode_flow.py
│   ├── train_task_refiner_v2.py
│   ├── train_latent_beta.py    # Beta latent retargeting model
│   └── train_eef_interface_stage1.py
├── eval/
│   ├── eval_act.py             # Canonical ACT offline evaluation
│   ├── eval_bidiff_repair.py
│   ├── eval_keynode_flow.py
│   ├── eval_task_refiner_v2.py
│   └── eval_unitree_thumb.py   # Unitree thumb diagnosis
├── smoke/
│   ├── hand_retarget.py        # Manual hand-retargeting smoke check
│   └── privileged_info_dataset.py
├── ik_latent/
│   ├── apply_ik_latent_real_right_g2.py
│   ├── apply_ik_latent_real_left_xhand.py
│   ├── batch_apply_ik_latent_xhand_to_g2_real.py
│   ├── eval_ik_latent_all_to_all_replay.py
│   └── visualize_latent_beta_retarget.py
├── teleop/
│   ├── teleop_sim.py           # Quest teleop server
│   └── teleop_collect.py       # Record teleop to HDF5
├── data/
│   ├── canonicalize_refiner_v2.py
│   ├── check_quality.py        # HDF5 quality scanner
│   ├── export_keynode_labels.py
│   ├── generate_augmented_demos.py
│   └── cut_tail.py
├── visualization/
│   ├── view_env.py             # Static scene viewer
│   ├── replay_hdf5.py          # Replay HDF5 in SAPIEN
│   ├── play_cameras.py         # Playback recorded camera streams
│   ├── hdf5_to_video.py        # Export HDF5 RGB to MP4
│   ├── visualize_robots.py     # Robot URDF viewer
│   ├── visualize_quest_raw.py  # Raw Quest data viewer
│   ├── demo_random_action.py   # Random action test
│   └── demo_random_action_eef.py # EEF-only random action test
```
