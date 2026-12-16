"""Check scene reproducibility and fixed-initialization replay on validation seeds."""

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import DATA, HORIZONS, NAME, RAW, RESERVED, ROOT
from sim import initialize, read_episode, require


def start(seed):
    setup = json.loads((DATA / "setup.json").read_text())
    return initialize(
        seed,
        HORIZONS[NAME],
        np.array(setup["qpos"], np.float32),
        np.array(setup["qvel"], np.float32),
    )


def initial_state(seed):
    env = start(seed)
    objects = env.get_privileged_info()["objects"]
    state = np.concatenate([np.r_[p, q] for p, q in objects.values()])
    require(np.isfinite(state).all() and not env._check_success(), "Invalid reset")
    env.step(np.concatenate(env.agent.get_qpos()))
    require(np.isfinite(np.concatenate(env.agent.get_qpos())).all(), "Invalid step")
    return state


def reference(seed):
    require(seed in RESERVED[NAME][0], "Expected validation seed")
    row, data = read_episode(RAW / f"{NAME}_seed{seed}_xhand.hdf5")
    env = start(seed)
    q0 = np.concatenate(env.agent.get_qpos())
    for t, a in enumerate(data["actions"]):
        _, _, done, truncated, info = env.step(a)
        if done or truncated:
            break
    return {
        "seed": seed,
        "initial_max_diff_rad": float(np.max(np.abs(q0 - data["qpos"][0]))),
        "original_first": row["first_success"],
        "fixed_first": t + 1 if info["success"] else None,
    }


if __name__ == "__main__":
    os.environ["CROSS_EEF_SIM_NO_RENDER"] = "1"
    out = ROOT / "outputs/p2" / NAME
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(reference, RESERVED[NAME][0]))
    seeds = [1001, 1002, 1003]
    states = np.stack([initial_state(s) for s in seeds])
    require(
        len(np.unique(states, axis=0)) == 3
        and np.array_equal(states[0], initial_state(1001)),
        "Seed probe failed",
    )
    result = {"task": NAME, "fixed_replay": rows, "repeatable_distinct_resets": seeds}
    print(result)
    (out / "diagnostics.json").write_text(json.dumps(result, indent=2))
