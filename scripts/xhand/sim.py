"""Run only inside the P0 simulator environment."""

import argparse
import fcntl
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import COUNTS, DATA, FPS, NAME, RAW, ROOT, H, W, manifest, split_of

sys.path.insert(0, str(ROOT / "scripts/validation"))
from xhand_p0 import NATIVE, SIDES, TASKS, read_episode, require

sys.path.insert(0, str(NATIVE / "src"))


def initialize(seed: int, horizon: int, qpos: np.ndarray, qvel: np.ndarray):
    from cross_eef_sim.envs.factory import EnvironmentFactory

    env = EnvironmentFactory().create_env(
        TASKS[NAME],
        robot_combination="xarm7_xhand",
        controller_type="pd",
        control_freq=FPS,
        horizon=horizon,
    )
    # Native arena builders rewrite shared temporary OBJ files during reset.
    (ROOT / "outputs").mkdir(exist_ok=True)
    with (ROOT / "outputs" / ".xhand-reset.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _, info = env.reset(seed=seed)
    require(
        info["sim_steps_per_control"] == 24 and info["sim_hz"] == 480, "Timing mismatch"
    )
    for side, q, v in zip(SIDES, np.split(qpos, 2), np.split(qvel, 2)):
        arm = getattr(env.agent, side)
        require(
            [j.name for j in arm.robot.get_active_joints()]
            == list(arm.controller.config.joint_names)
            and not arm.uses_normalized_actions
            and not arm.controller.config.use_delta,
            "Joint mismatch",
        )
        arm.robot.set_qpos(q)
        arm.robot.set_qvel(v)
    return env


def reset(seed, horizon, setup, qpos, qvel):
    import sapien

    env = initialize(seed, horizon, qpos, qvel)
    camera = env.scene.add_camera("base_camera", W, H, 1.0, 0.05, 10.0)
    k = np.array(setup["K"])
    s = W / 640
    camera.set_perspective_parameters(
        0.05, 10.0, k[0, 0] * s, k[1, 1] * s, (W - 1) / 2, (H - 1) / 2, 0.0
    )
    camera.set_entity_pose(sapien.Pose(np.array(setup["pose"], dtype=np.float32)))
    return env, camera


def observe(env, camera):
    q = np.concatenate(env.agent.get_qpos())
    env.scene.update_render()
    camera.take_picture()
    rgb = camera.get_picture("Color")[..., :3]
    require(
        np.isfinite(q).all() and np.isfinite(rgb).all() and np.ptp(rgb) > 0,
        "Invalid observation",
    )
    return q, (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def render(job):
    path, setup = job
    row, data = read_episode(path)
    n = row["first_success"]
    seed = row["seed"]
    env, camera = reset(
        seed, row["frames"] + 1, setup, data["qpos"][0], data["qvel"][0]
    )
    frames = np.empty((n, H, W, 3), np.uint8)
    actions = data["actions"][:n]
    for t, action in enumerate(actions):
        q, frames[t] = observe(env, camera)
        v = np.concatenate([getattr(env.agent, s).robot.get_qvel() for s in SIDES])
        require(
            np.array_equal(q, data["qpos"][t]) and np.array_equal(v, data["qvel"][t]),
            f"Drift {seed}/{t}",
        )
        require(env.action_space.contains(action), "Action bounds")
        _, reward, term, trunc, info = env.step(action)
        require(
            not trunc
            and term == info["success"] == (t == n - 1)
            and reward == data["rewards"][t],
            "Terminal mismatch",
        )
    np.savez_compressed(
        DATA / f"{seed}.npz", rgb=frames, qpos=data["qpos"][:n], action=actions
    )
    split = split_of(seed)
    return {
        "seed": seed,
        "split": split,
        "frames": n,
        "original": row["frames"],
        "calibration": row["calibration"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True, parents=True)
    paths = sorted(RAW.glob("*.hdf5"))
    if W == 320:
        paths = [
            RAW / f"{NAME}_seed{r['seed']}_xhand.hdf5"
            for r in manifest()
            if r["split"] == "train"
        ]
    _row, data = read_episode(RAW / f"{NAME}_seed0_xhand.hdf5")
    base = "obs/sensor_param/base_camera/"
    setup = {
        "task": NAME,
        "K": data[base + "intrinsic_cv"].tolist(),
        "pose": data[base + "world_T_camera_sapien"].tolist(),
        "qpos": data["qpos"][0].tolist(),
        "qvel": data["qvel"][0].tolist(),
        "size": [W, H],
        "fps": FPS,
    }
    (DATA / "setup.json").write_text(json.dumps(setup, indent=2))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for r in pool.map(render, [(p, setup) for p in paths]):
            rows.append(r)
            print(r, flush=True)
    require(
        len(rows)
        == len({r["seed"] for r in rows})
        == (COUNTS[NAME] if W == 192 else len(paths)),
        "Unexpected corpus",
    )
    (DATA / "episodes.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
