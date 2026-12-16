"""Replay saved controls offline to measure object motion and hand contact."""

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from common import DATA, HORIZONS, NAME, RAW, ROOT, manifest
from sim import initialize, read_episode, require

BASE = ROOT / "outputs/p25" / NAME
OBJECTS = {"CanSortDual": ["red_can", "blue_can"], "LaptopCleanup": ["mouse"]}[NAME]


def first(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0] + 1) if len(idx) else None


def replay(job):
    seed, folder, matched, out = job
    row, d = read_episode(RAW / f"{NAME}_seed{seed}_xhand.hdf5")
    setup = json.loads((DATA / "setup.json").read_text())
    init = [
        d[k][0] if matched else np.array(setup[k], np.float32) for k in ("qpos", "qvel")
    ]
    env = initialize(seed, HORIZONS[NAME], *init)
    n = row["first_success"]
    if folder:
        with np.load(folder / f"seed_{seed}.npz") as tr:
            pred = tr["raw_prediction"]
            q = tr["qpos"]
    else:
        pred = d["actions"][:n]
        q = d["qpos"][:n]
    a = np.clip(pred, env.action_space.low, env.action_space.high)

    def positions():
        return np.stack([getattr(env, k).get_pose().p for k in OBJECTS])

    p0 = positions()
    pos = []
    contacts = []
    pinch = []
    stages = []
    for i, x in enumerate(a):
        require(
            np.array_equal(np.concatenate(env.agent.get_qpos()), q[i]),
            f"Drift at {seed}/{i}",
        )
        _, _, term, trunc, info = env.step(x)
        pos.append(positions())
        pairs = [
            tuple(b.entity.name for b in c.bodies)
            for c in env.scene.get_contacts()
            if c.points
        ]
        contacts.append(
            [
                any(k in pair and any("hand" in b for b in pair) for pair in pairs)
                for k in OBJECTS
            ]
        )
        if NAME == "LaptopCleanup":
            links = [b for pair in pairs if "mouse" in pair for b in pair]
            pinch.append(
                "table" not in links
                and any("thumb" in b for b in links)
                and any(
                    any(d in b for d in ("mid", "index", "ring", "pinky"))
                    for b in links
                )
            )
            stages.append(
                [
                    env.laptop.is_screen_closed(threshold=-0.5),
                    env.laptop.point_on_keyboard_surface(pos[-1][0], z_tol=0.04),
                ]
            )
        else:
            stages.append(
                [
                    env._point_in_bin(x, getattr(env, c + "_box"))
                    for x, c in zip(pos[-1], ("red", "blue"), strict=True)
                ]
            )
        if term or trunc:
            require(i + 1 == len(a), "Early termination")
    success = bool(info["success"])
    require(
        success
        == (
            not folder
            or json.loads((folder / f"seed_{seed}.json").read_text())["success"]
        ),
        "Outcome mismatch",
    )
    pos = np.asarray(pos)
    contacts = np.asarray(contacts)
    stages = np.asarray(stages)
    np.savez_compressed(
        out / f"seed_{seed}.npz",
        initial=p0,
        positions=pos,
        contact=contacts,
        stage=stages,
        mouse_pinch=pinch,
    )
    result = {
        "seed": seed,
        "success": success,
        "steps": len(a),
        "clip": int(np.any(a != pred, axis=1).sum()),
        "max_clip": float(abs(a - pred).max()),
    }
    for j, k in enumerate(OBJECTS):
        z = pos[:, j, 2] - p0[j, 2]
        lift = (z > 0.02) & contacts[:, j]
        grip = lift if k != "mouse" else lift & np.asarray(pinch)
        result[k] = {
            "lift": first(np.convolve(lift.astype(int), np.ones(3), "valid") == 3),
            "initial": p0[j].tolist(),
            "first_contact": first(contacts[:, j]),
            "peak_m": float(z.max()),
            "grasp": first(np.convolve(grip.astype(int), np.ones(3), "valid") == 3),
            "end": pos[-1, j].tolist(),
        }
    for j, k in enumerate(
        ("closed", "keyboard") if NAME == "LaptopCleanup" else ("red", "blue")
    ):
        result[k] = {"first": first(stages[:, j]), "final": bool(stages[-1, j])}
    # Synchronous deviations include phase shifts. No time alignment to future observations.
    windows = (
        [0, 350, 600, 720, n] if NAME == "LaptopCleanup" else [0, 400, 650, 950, n]
    )
    result["windows"] = []
    for start, stop in itertools.pairwise(windows):
        stop = min(len(q), stop, n)
        if start >= stop:
            continue
        s = slice(start, stop)
        result["windows"].append(
            {
                "start": start,
                "stop": stop,
                "action_mae": float(abs(pred[s] - d["actions"][s]).mean()),
                "state_mae": float(abs(q[s] - d["qpos"][s]).mean()),
                "clipped": int(np.any(pred[s] != a[s], axis=1).sum()),
            }
        )
    return result


def main():
    os.environ["CROSS_EEF_SIM_NO_RENDER"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("folder", nargs="?", type=Path)
    args = parser.parse_args()
    out = BASE / "analysis" / args.label
    out.mkdir(parents=True, exist_ok=True)
    allowed = {r["seed"] for r in manifest() if r["split"] in ("train", "val")}
    seeds = sorted(allowed)
    matched = True
    if args.folder:
        meta = json.loads((args.folder / "summary.json").read_text())
        seeds = [r["seed"] for r in meta["results"]]
        matched = meta.get("initial", "fixed") == "demo"
        require(set(seeds) <= allowed, "Development scenes only")
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(replay, [(s, args.folder, matched, out) for s in seeds]))
    (out / "metrics.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(
            r["seed"],
            r["success"],
            [
                (k, r[k]["first_contact"], r[k]["grasp"], round(r[k]["peak_m"], 3))
                for k in OBJECTS
            ],
        )


if __name__ == "__main__":
    main()
