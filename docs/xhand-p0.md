# Replaying the CrossEEF v5.9 XHAND demonstrations

This offline diagnostic uses the bundled simulator directly. The G2 harness
in `uni_robot_agent/integrations/crosseef/tasks.py` and its
`scripts/validation/replay_verify_hdf5.py` assume gripper-specific actions
and different metadata. Neither is needed for XHAND replay.

## Reproduce from the repository root

Use Python 3.11 on Linux. Place the four downloaded archives outside Git.
Each contains a task directory with one HDF5 file and one metadata JSON per seed.

Place the ZIP files in `datasets/archives/` or set `XHAND_ARCHIVE_DIR` to their directory.

```bash
python3.11 -m venv .venv-crosseef
source .venv-crosseef/bin/activate
python -m pip install -r uni_robot_agent/integrations/crosseef/native/requirements.txt pillow==13.0.0
XHAND_ARCHIVE_DIR="${XHAND_ARCHIVE_DIR:-datasets/archives}"
mkdir -p datasets/data-xhand
for task in CanSortDual Handover LaptopCleanup LiftTray; do
    unzip -n "$XHAND_ARCHIVE_DIR/${task}_xhand.zip" -d datasets/data-xhand
done
python scripts/crosseef_assets.py verify
python scripts/validation/xhand_p0.py audit
python scripts/validation/xhand_p0.py replay --seed 0
env -u DISPLAY -u WAYLAND_DISPLAY python scripts/validation/xhand_p0.py render --seed 0
OPENBLAS_NUM_THREADS=1 python scripts/validation/xhand_p0.py replay --workers 8
```

Pass `--data` to change the dataset root or `--output` to change the default
`outputs/p0`. Each run replaces its mode/seed JSONL report. A seed filter
selects all matching tasks. Replay disables rendering. Render requires Vulkan
and captures the initialized scene and the first successful post-step scene.
The snapshot checksum manifest omits the added XHAND assets. Verify actual
loading on both sides even if the checksum command succeeds.

## Contract and interpretation

Paths below are relative to `uni_robot_agent/integrations/crosseef/native/src/cross_eef_sim`.
Use `envs/factory.py` with explicit `xarm7_xhand` and `pd`. Pass the seed to
`reset` only. The loader builds both robots and initializes their controllers.
Set each articulation's qpos and qvel from observation zero once. Keep the
controller's interpolation start intact. Never write future states during replay.
The seed recreates scene placement. Check it against available initial object
poses and screen angle. No full engine snapshot is supplied.

| Task | Factory ID | Native success check in envs/tasks |
|---|---|---|
| CanSortDual | BimanualCanSortDual | can_sort.py checks each can center in its matching box |
| Handover | BimanualTransport | transport.py tests the lower quarter point of the can in the target bin, with no separate handoff test |
| LaptopCleanup | BimanualLaptopCleanup | laptop_cleanup.py requires a closed screen and mouse on keyboard |
| LiftTray | BimanualLiftTray | lift_tray.py requires the computed pot bottom over 5 cm above the table |

`envs/base.py` returns an empty observation for these tasks. Read joints
from the agent and explicitly create cameras. At 20 Hz each action advances
24 physics steps at 480 Hz. The default horizon is 1,000. Replay uses T+1 to
avoid artificial truncation, including when the recording exceeds 1,000 steps.
It intentionally continues after success for diagnostics. The JSONL field
`exact` compares available initial object state, every pre-step qpos and qvel,
and all post-step rewards, termination, truncation and success flags. It does
not compare pixels, hidden physics state or subsequent privileged poses.
First success is one-based. A policy rollout must stop on termination or
truncation and use a predetermined horizon independent of the test trajectory.

### HDF5 layout under traj_0

| Field | Shape and meaning |
|---|---|
| actions | float32 [T,38], absolute PD joint targets in radians |
| obs/agent/{left,right}_qpos | float32 [T,19] per side, pre-step joint position in radians |
| obs/agent/{left,right}_qvel | float32 [T,19] per side, pre-step velocity in rad/s |
| obs/agent/{left,right}_qpos_cmd | float32 [T,19] per side, equal to the action halves |
| obs/agent/{left,right}_qpos_urdf_xml | float32 [T,19] per side, commands in XML order, exclude from inputs |
| rewards, success, terminated, truncated | [T] each, float32 reward and boolean flags |
| privileged_info/objects/*/{pos,quat} | [P,3] world position in metres and [P,4] wxyz quaternion, P can differ from T |
| privileged_info/extras/laptop_screen_qpos | optional [P] hinge angle |
| obs/sensor_param/*/intrinsic_cv | optional [3,3] for base and two wrist cameras |
| obs/sensor_param/base_camera/world_T_camera_sapien | optional [4,4] base camera pose |

The companion JSON contains the task ID, episode seed, controller, rate,
retargeting provenance and recorded outcome. No per-frame timestamps or RGB
are present in this delivery. Use t/20 seconds for pre-step t starting at zero.
The renderer infers 640 by 480 from the principal point convention in
`dataset/trajectory_hdf5.py` and applies the stored K matrix and pose.
For missing calibration it explicitly uses the same task's seed 0 camera.
This is a virtual viewpoint. Wrist extrinsics are unavailable.

`agents/base_bimanual.py` splits left then right. Each side starts with joint1
through joint7, followed by these active joints with the side and hand prefix
removed, in order.

```text
thumb_bend_joint index_bend_joint mid_joint1 ring_joint1 pinky_joint1
thumb_rota_joint1 index_joint1 mid_joint2 ring_joint2 pinky_joint2
thumb_rota_joint2 index_joint2
```

See `agents/base_agent.py` and `agents/controllers/pd_joint_pos.py` for absolute,
unnormalized targets and interpolation. The validator checks action bounds,
the controller ordering and both representations of the commands.

## Next experiment

Start with Handover. Split by episode and check for near-duplicate augmented
trajectories before fitting normalization. Render RGB before each action in
the verified replay and pair with measured left/right qpos and the action at
the same index. Include the action that first succeeds and discard the tail.
Do not feed privileged objects, targets, flags or future observations to ACT.
Use the same virtual camera and joint order at inference. Define a fixed
task-specific starting pose from training data and validate it independently
of held-out actions. Pin LeRobot in a separate environment, validate one
dataset round trip, then test a short ACT training run, checkpoint reload
and closed-loop evaluation on held-out seeds. Report replay and policy
outcomes separately. Keep four independent policies.
