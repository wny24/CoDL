"""Verify a CoDL trajectory bundle by replaying only its actions in fresh CPU PhysX."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import h5py
import numpy as np

from uni_robot_agent.integrations.crosseef.recorder import CAMERA_KEYS, bundle_lock
from uni_robot_agent.integrations.crosseef.tasks import ROBOT, native_episode

JOINT_ERROR_LIMIT = 0.05


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_data(group, n, strict_rgb, camera):
    def finite(name, ds):
        if isinstance(ds, h5py.Dataset) and np.issubdtype(ds.dtype, np.inexact):
            _require(np.isfinite(ds[()]).all(), f"Non-finite values in {name}")
    group.visititems(finite)

    for name in ("terminated", "truncated", "success", "rewards"):
        ds = group[name]
        _require(ds.shape == (n,), f"Invalid {name} shape {ds.shape}")
        expected = np.float32 if name == "rewards" else np.bool_
        _require(ds.dtype == expected, f"Invalid {name} dtype {ds.dtype}")

    for side in ("left", "right"):
        qpos = group[f"obs/agent/{side}_qpos"]
        qvel = group[f"obs/agent/{side}_qvel"]
        _require(qpos.ndim == 2 and qpos.shape[0] == n and qpos.shape[1] >= 8 and
                 qvel.shape == qpos.shape and qpos.dtype == qvel.dtype == np.float32,
                 f"Invalid {side} proprioception")

    objects = group["privileged_info/objects"]
    _require(isinstance(objects, h5py.Group) and len(objects) > 0, "Missing privileged objects")
    for name, obj in objects.items():
        for key, width in (("pos", 3), ("quat", 4)):
            ds = obj[key]
            _require(ds.shape == (n, width) and ds.dtype == np.float32,
                     f"Invalid privileged object {name}/{key}")
    if strict_rgb:
        for name in CAMERA_KEYS:
            rgb = group[f"obs/sensor_data/{name}/rgb"]
            _require(rgb.ndim == 4 and rgb.shape[0] == n and rgb.shape[3] == 3 and
                     min(rgb.shape[1:3]) > 0 and rgb.dtype == np.uint8, f"Invalid RGB in {name}")
            if camera:
                _require(rgb.shape[1:3] == (camera["height"], camera["width"]),
                         f"RGB dimensions disagree with metadata for {name}")
            for t in range(n):
                frame = rgb[t]
                _require(np.any(frame != frame[0, 0]), f"Blank RGB in {name} at step {t}")


def _replay(group, meta, result):
    info = meta["env_info"]
    episode, = meta["episodes"]
    config = info["env_kwargs"]
    seed = episode["reset_kwargs"]["seed"]
    actions = group["actions"][:]
    n = len(actions)
    _require(config["controller_type"] == "pd" and not info["normalize_action"],
             "Expected physical xArm7/G2 PD position targets")
    _require(all(config.get(f"{side}_robot_combination") in (None, ROBOT) for side in ("left", "right"))
             and config["robot_combination"] == ROBOT, "Unexpected robot combination")
    _require(config["seed"] == seed and episode["group"] == "traj_0" and episode["elapsed_steps"] == n,
             "Episode metadata disagrees with trajectory")
    _require(info["max_episode_steps"] >= n and np.isfinite(config["control_freq"]) and
             config["control_freq"] > 0 and np.isclose(config["control_freq"], group.attrs["control_freq"]),
             "Invalid horizon or control frequency")

    arm_columns = [*range(7), *range(8, 15)]
    limit = .10 if meta.get("source_type") == "privileged" else .12
    result.update(task=info["env_id"], seed=seed, total_steps=n, replayed_success=False,
                  max_joint_replay_error_rad=0., max_arm_action_delta_rad=0.,
                  max_gripper_opening_delta=0., steps_replayed=0)
    with native_episode(info["env_id"], seed, info["max_episode_steps"], render=False,
                        control_freq=config["control_freq"],
                        compensate_coriolis_centrifugal=config["compensate_coriolis_centrifugal"]) as env:
        bounds_lo, bounds_hi = env.agent.get_physical_action_bounds()
        _require(np.all(actions >= bounds_lo - 1e-5) and np.all(actions <= bounds_hi + 1e-5),
                 "Action exceeds native physical joint or gripper bounds")
        previous = np.concatenate([
            agent.robot.get_qpos()[np.asarray(agent.controller.active_joint_indices)[:7]]
            for agent in (env.agent.left, env.agent.right)])
        grippers = [7, 15]
        span = bounds_hi[grippers] - bounds_lo[grippers]
        previous_opening = np.clip([
            (bounds_hi[col] - agent.robot.get_qpos()[agent.controller.active_joint_indices[-1]]) / width
            for agent, col, width in zip((env.agent.left, env.agent.right), grippers, span)], 0, 1)
        opening_limit = .10 if meta.get("source_type") == "privileged" else 1.
        for t, action in enumerate(actions):
            opening = (action[grippers] - bounds_lo[grippers]) / span
            opening_delta = float(np.max(np.abs(opening - previous_opening)))
            result["max_gripper_opening_delta"] = max(result["max_gripper_opening_delta"], opening_delta)
            _require(opening_delta <= opening_limit + 1e-5, f"Gripper delta exceeds {opening_limit} at step {t}")
            previous_opening = opening
            delta = float(np.max(np.abs(action[arm_columns] - previous)))
            result["max_arm_action_delta_rad"] = max(result["max_arm_action_delta_rad"], delta)
            _require(delta <= limit + 1e-5, f"Arm target delta {delta:.5f} rad exceeds {limit} at step {t}")
            previous = action[arm_columns]
            for side in ("left", "right"):
                robot = getattr(env.agent, side).robot
                q = np.asarray(robot.get_qpos())
                expected = group[f"obs/agent/{side}_qpos"][t]
                _require(expected.shape == q.shape and np.isfinite(q).all() and
                         np.isfinite(robot.get_qvel()).all(), f"Invalid replay {side} joints")
                error = float(np.max(np.abs(q - expected)))
                result["max_joint_replay_error_rad"] = max(result["max_joint_replay_error_rad"], error)

            _, reward, terminated, truncated, _ = env.step(action)
            success = bool(env._check_success())
            result["steps_replayed"] = t + 1
            result["replayed_success"] = success
            _require(np.isfinite(reward), f"Non-finite replay reward at step {t}")
            _require(success == bool(group["success"][t]), f"Success mismatch at step {t}")
            _require(bool(terminated) == bool(group["terminated"][t]) and
                     bool(truncated) == bool(group["truncated"][t]), f"Termination mismatch at step {t}")
            _require(not (terminated or truncated) or t + 1 == n, f"Actions after terminal step {t}")
        for agent in (env.agent.left, env.agent.right):
            _require(np.isfinite(agent.robot.get_qpos()).all() and np.isfinite(agent.robot.get_qvel()).all(),
                     "Non-finite final replay state")
    _require(result["max_joint_replay_error_rad"] <= JOINT_ERROR_LIMIT,
             f"Maximum joint replay error exceeds {JOINT_ERROR_LIMIT} rad")
    _require(result["replayed_success"] and group.attrs["success"] and episode["success"],
             "Episode did not reach recorded and replayed task success")


def verify(path: Path, strict_rgb: bool = False) -> dict[str, Any]:
    result = {"path": str(path), "passed": False}
    try:
        with ExitStack() as resources:
            with bundle_lock(path.parent, exclusive=False):
                meta = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
                h5 = resources.enter_context(h5py.File(path, "r"))
            _require(meta["schema_version"] == h5.attrs["schema_version"] == "cross_eef_sim/trajectory/v1",
                     "Unsupported trajectory schema")
            _require(meta["env_info"]["obs_alignment"] == h5.attrs["obs_alignment"] == "pre_step",
                     "Expected pre-step observations")
            group = h5["traj_0"]
            actions = group["actions"]
            _require(actions.ndim == 2 and actions.shape[1] == 16 and actions.shape[0] > 0
                     and actions.dtype == np.float32, "Expected nonempty float32 [T,16] actions")
            _check_data(group, len(actions), strict_rgb, meta["env_info"].get("camera"))
            _replay(group, meta, result)
            result["passed"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="HDF5 file or directory searched recursively")
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--strict-rgb", action="store_true", help="Require three nonblank RGB views on every tick")
    args = parser.parse_args(argv)
    paths = sorted(args.input.rglob("*.hdf5")) if args.input.is_dir() else [args.input]
    reports = [verify(path, args.strict_rgb) for path in paths]
    passed = bool(reports) and all(r["passed"] for r in reports)
    report = dict(passed=passed, files=reports)
    if not paths:
        report["error"] = "No .hdf5 files found"
    body = json.dumps(report, indent=2, allow_nan=False)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(body + "\n", encoding="utf-8")
    print(body)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
