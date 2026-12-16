"""Audit CrossEEF v5.9 XHAND demos and replay raw actions in bundled SAPIEN."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

NATIVE = (
    Path(__file__).resolve().parents[2] / "uni_robot_agent/integrations/crosseef/native"
)
TASKS = {
    "CanSortDual": "BimanualCanSortDual",
    "Handover": "BimanualTransport",
    "LaptopCleanup": "BimanualLaptopCleanup",
    "LiftTray": "BimanualLiftTray",
}
SIDES = ("left", "right")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read_episode(path: Path) -> tuple[dict, dict]:
    meta = json.loads(path.with_suffix(".metadata.json").read_text())
    (episode,) = meta["episodes"]
    task = path.parent.name
    seed = episode["episode_seed"]
    env = meta["env_info"]
    cfg = env["env_kwargs"]
    require(
        env["env_id"] == TASKS[task] and seed == cfg["seed"], "Task or seed mismatch"
    )
    require(
        cfg["controller_type"] == "pd" and cfg["robot_combination"] == "xarm7_xhand",
        "Expected XHAND PD demonstrations",
    )
    n = episode["elapsed_steps"]
    data = {}

    def collect(key: str, ds: h5py.Dataset) -> None:
        if isinstance(ds, h5py.Dataset):
            x = ds[()]
            require(np.isfinite(x).all(), f"Nonfinite {key}")
            if not key.startswith(("obs/sensor_param/", "privileged_info/")):
                require(len(x) == n, f"Length mismatch in {key}")
            data[key] = x

    with h5py.File(path) as f:
        require(
            list(f) == ["traj_0"]
            and f.attrs["obs_alignment"] == "pre_step"
            and f.attrs["task_name"] == TASKS[task]
            and f.attrs["robot_combination"] == cfg["robot_combination"]
            and f.attrs["retarget_method"] == "CrossEEF_v5.9",
            "Unexpected schema",
        )
        g = f["traj_0"]
        require(g.attrs["control_freq"] == cfg["control_freq"] == 20, "Unexpected rate")
        require("sensor_data" not in g["obs"], "Expected calibration-only data")
        g.visititems(collect)
        accepted = all(
            g.attrs[k]
            for k in ("success", "retarget_replay_success", "retarget_replay_accepted")
        )
    lengths = {len(x) for k, x in data.items() if k.startswith("privileged_info/")}
    require(len(lengths) == 1 and min(lengths) > 0, "Invalid privileged stream")
    a = data["actions"]
    require(a.shape == (n, 38) and a.dtype == np.float32, "Invalid actions")
    for key in ("qpos", "qvel", "qpos_cmd", "qpos_urdf_xml"):
        parts = [data[f"obs/agent/{side}_{key}"] for side in SIDES]
        require(all(x.shape == (n, 19) and x.dtype == np.float32 for x in parts), key)
        data[key] = np.hstack(parts)
    require(np.array_equal(a, data["qpos_cmd"]), "Command order mismatch")
    # URDF traversal groups fingers, unlike SAPIEN active-joint order.
    xml_order = [*range(8), 12, 17, 8, 13, 18, 9, 14, 10, 15, 11, 16]
    for cmd, xml in zip(np.hsplit(a, 2), np.hsplit(data["qpos_urdf_xml"], 2)):
        require(np.array_equal(cmd[:, xml_order], xml), "XML command mismatch")
    for key in ("success", "terminated", "truncated", "rewards"):
        dtype = np.float32 if key == "rewards" else np.bool_
        require(data[key].shape == (n,) and data[key].dtype == dtype, key)
    success = data["success"]
    require(accepted and episode["success"] and success.any(), "Missing success")
    return {
        "task": task,
        "seed": seed,
        "frames": n,
        "privileged_frames": lengths.pop(),
        "first_success": int(success.argmax()) + 1,
        "calibration": "obs/sensor_param/base_camera/intrinsic_cv" in data,
        "last_success": bool(success[-1]),
        "action_min": float(a.min()),
        "action_max": float(a.max()),
    }, data


def snapshot(env, data: dict, path: Path) -> None:
    import sapien
    from PIL import Image

    prefix = "obs/sensor_param/base_camera/"
    k = data[prefix + "intrinsic_cv"]
    # Infer dimensions using trajectory_hdf5.intrinsic_cv_from_fovy_vertical.
    w, h = (round(2 * c + 1) for c in k[:2, 2])
    camera = env.scene.add_camera("base_camera", w, h, 1.0, 0.05, 10.0)
    camera.set_perspective_parameters(
        0.05, 10.0, k[0, 0], k[1, 1], k[0, 2], k[1, 2], 0.0
    )
    camera.set_entity_pose(sapien.Pose(data[prefix + "world_T_camera_sapien"]))
    env.scene.update_render()
    camera.take_picture()
    rgb = camera.get_picture("Color")[..., :3]
    require(np.isfinite(rgb).all() and np.ptp(rgb) > 0, "Invalid render")
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(path)
    env.scene.remove_camera(camera)


def replay(path: Path, row: dict, data: dict, output: Path | None) -> None:
    from cross_eef_sim.envs.factory import EnvironmentFactory

    task, seed = row["task"], row["seed"]
    if output and not row["calibration"]:
        # A shared virtual camera is a rendering choice, not recovered metadata.
        reference, ref = read_episode(path.parent / f"{task}_seed0_xhand.hdf5")
        require(reference["calibration"], "Missing seed 0 camera")
        data.update(
            {
                k: v
                for k, v in ref.items()
                if k.startswith("obs/sensor_param/base_camera/")
            }
        )
    env = EnvironmentFactory().create_env(
        TASKS[task],
        robot_combination="xarm7_xhand",
        controller_type="pd",
        control_freq=20.0,
        horizon=row["frames"] + 1,
    )
    obs, info = env.reset(seed=seed)
    row.update(reset_info=info, obs_keys=list(obs), joints={})
    a = data["actions"]
    space = env.action_space
    require(
        space.shape == (38,) and (a >= space.low).all() and (a <= space.high).all(),
        "Actions outside physical limits",
    )
    for side in SIDES:
        arm = getattr(env.agent, side)
        names = [j.name for j in arm.robot.get_active_joints()]
        require(
            names == list(arm.controller.config.joint_names)
            and not arm.uses_normalized_actions
            and not arm.controller.config.use_delta,
            "Unexpected joint mapping",
        )
        row["joints"][side] = names
        # Preserve the loader's PD interpolation start. Resetting it changes step 1.
        arm.robot.set_qpos(data[f"obs/agent/{side}_qpos"][0])
        arm.robot.set_qvel(data[f"obs/agent/{side}_qvel"][0])
    if output:
        snapshot(env, data, output / f"{task}_{seed}_initial.png")

    errors = {}

    def compare(key: str, actual, expected) -> None:
        delta = float(np.max(np.abs(actual - expected)))
        require(np.isfinite(delta), key)
        errors[key] = max(errors.get(key, 0.0), delta)

    flags = []
    # Diagnostic replay intentionally includes the recorded post-success tail.
    for t, action in enumerate(a):
        compare("qpos", np.concatenate(env.agent.get_qpos()), data["qpos"][t])
        compare(
            "qvel",
            np.concatenate([getattr(env.agent, s).robot.get_qvel() for s in SIDES]),
            data["qvel"][t],
        )
        # The privileged stream has no guaranteed XHAND time alignment.
        # Only its initial state is used to validate reset.
        if t == 0:
            state = env.get_privileged_info()
            for name, (pos, quat) in state["objects"].items():
                key = f"privileged_info/objects/{name}/"
                compare("position", pos, data[key + "pos"][t])
                compare("quaternion", quat, data[key + "quat"][t])
            for name, value in state["extras"].items():
                key = "privileged_info/extras/" + name
                if key in data:
                    compare(name, value, data[key][t])
        _, reward, term, trunc, info = env.step(action)
        flags.append((reward, term, trunc, info["success"]))
        if output and info["success"] and "hit" not in row:
            snapshot(env, data, output / f"{task}_{seed}_success.png")
            row["hit"] = t + 1
    keys = ("rewards", "terminated", "truncated", "success")
    mismatches = {
        k: int(np.count_nonzero(np.asarray(x) != data[k]))
        for k, x in zip(keys, zip(*flags))
    }
    hits = np.flatnonzero([f[-1] for f in flags])
    row.update(
        max_error=errors,
        mismatches=mismatches,
        replay_first=int(hits[0]) + 1 if hits.size else None,
        replay_last=bool(flags[-1][-1]),
        exact=max(errors.values()) == 0 and not any(mismatches.values()),
    )


def process(job: tuple[Path, str, Path]) -> dict:
    path, mode, output = job
    try:
        row, data = read_episode(path)
        if mode != "audit":
            replay(path, row, data, output if mode == "render" else None)
        return row
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        return {"file": path.name, "error": repr(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["audit", "replay", "render"])
    parser.add_argument("--data", type=Path, default=Path("datasets/data-xhand"))
    parser.add_argument("--output", type=Path, default=Path("outputs/p0"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    sys.path.insert(0, str(NATIVE / "src"))
    os.environ["CROSS_EEF_SIM_NO_RENDER"] = "0" if args.mode == "render" else "1"
    args.output.mkdir(parents=True, exist_ok=True)
    pattern = "*.hdf5" if args.seed is None else f"*_seed{args.seed}_xhand.hdf5"
    paths = sorted(args.data.glob("*/" + pattern))
    require(paths, "No matching episodes")
    if args.seed is None:
        require({p.parent.name for p in paths} == set(TASKS), "Expected all four tasks")
        require(
            {p.with_suffix(".metadata.json") for p in paths}
            == set(args.data.glob("*/*.metadata.json")),
            "Unpaired metadata",
        )
    jobs = [(p, args.mode, args.output) for p in paths]
    name = args.mode + ("" if args.seed is None else f"_{args.seed}")
    failed = 0
    with (
        (args.output / f"{name}.jsonl").open("w") as log,
        ProcessPoolExecutor(args.workers) as pool,
    ):
        for row in pool.map(process, jobs):
            print(json.dumps(row), file=log, flush=True)
            if "error" in row or not row.get("exact", True):
                failed += 1
                print(row.get("error", row.get("max_error")), flush=True)
    print(f"{len(paths)} episodes, {failed} errors or non-exact replays")
    sys.exit(int(bool(failed)))


if __name__ == "__main__":
    main()
