"""Collect a bimanual LiftTray demonstration from the seeded pot pose."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

if __package__:
    from .common import PrivilegedRunner, side_grasp_quat
else:
    from common import PrivilegedRunner, side_grasp_quat


def lift_tray(runner: PrivilegedRunner) -> None:
    runner.set_gripper("both", 0.85, steps=10, stage="Open grippers",
                       summary="Leave room for a handle between each pair of pads.")
    pot, quat = runner.privileged()["objects"]["pot"]
    rotation = Rotation.from_quat(np.roll(quat, -1))
    # Aim in from beyond each outer bar, slightly toward the far end of the tray.
    yaw = np.deg2rad(75)
    local_bars = [[-0.04, 0.31, 0.04], [-0.04, -0.31, 0.04]]
    bars = pot + rotation.apply(local_bars)
    order = np.argsort(bars[:, 1])  # The left arm is on the negative world Y side.
    approach = rotation.apply([[np.cos(yaw), -np.sin(yaw), 0],
                               [np.cos(yaw), np.sin(yaw), 0]])[order]
    grasp = bars[order] + 0.055 * approach
    # With vertical jaws the lower finger supports the bar during the lift.
    grasp_quats = np.array([side_grasp_quat(v, [0, 0, sign])
                            for v, sign in zip(approach, (1, -1))])

    poses = [runner.tcp_pose(side) for side in ("left", "right")]
    previous = np.stack([p for p, _ in poses])
    previous_quats = np.stack([q for _, q in poses])

    def move(target: np.ndarray, quats: np.ndarray, ticks: int, settle: int,
             stage: str, summary: str) -> None:
        nonlocal previous, previous_quats
        turns = [Slerp([0, 1], Rotation.from_quat(np.roll([a, b], -1, axis=1)))
                 for a, b in zip(previous_quats, quats)]
        for tick in range(1, ticks + 1):
            fraction = tick / ticks
            left, right = previous + (target - previous) * fraction
            left_q, right_q = [np.roll(turn(fraction).as_quat(), 1) for turn in turns]
            previous_steps = runner.recorder.total_steps
            runner.move_both_tcp(left, left_q, right, right_q, steps=1, stage=stage, summary=summary)
            if runner.recorder.total_steps == previous_steps:
                return
        runner.move_both_tcp(target[0], quats[0], target[1], quats[1], steps=settle,
                             pos_tol=0.003, stage=stage, summary=summary)
        previous, previous_quats = target, quats

    stages = [
        (previous + [0.02, 0, 0.075], previous_quats, 16, 4, "Clear tray",
         "Raise both wrists before turning toward the handles."),
        (grasp - approach * 0.09 + [0, 0, 0.09], grasp_quats, 45, 8, "Orient grippers",
         "Turn the open jaws vertically outside the two handles."),
        (grasp - approach * 0.085, grasp_quats, 22, 8, "Lower beside handles",
         "Descend outside the tray to the height of the handle bars."),
        (grasp, grasp_quats, 24, 8, "Straddle handles",
         "Advance from opposite sides with a finger above and below each bar."),
    ]
    for target, quats, ticks, settle, stage, summary in stages:
        move(target, quats, ticks, settle, stage, summary)
        tray, _ = runner.privileged()["objects"]["pot"]
        if np.linalg.norm(tray - pot) > 0.015:
            return

    # Leave the jaws spaced for the 20 mm bars to avoid squeezing the tray sideways.
    runner.set_gripper("both", 0.19, steps=19, stage="Grasp handles",
                       summary="Close the jaws to support the bars on the lower pads.")
    move(grasp + [0, 0, 0.032], grasp_quats, 18, 6, "Lift clear",
         "Raise both handles together for a low test lift.")
    runner.hold(8, stage="Steady tray", summary="Hold the loaded grasp above the table.")
    raised, _ = runner.privileged()["objects"]["pot"]
    if raised[2] - pot[2] >= 0.016:
        move(grasp + [0, 0, 0.09], grasp_quats, 24, 6, "Raise tray",
             "Continue lifting until the tray clears the native height threshold.")


def collect(seed: int, output: Path, record_cameras: bool) -> dict:
    runner = PrivilegedRunner("LiftTray", seed, output, record_cameras=record_cameras,
                              max_steps=249, script_path=__file__)
    lift_tray(runner)
    runner.check_success()
    pot_pos, _ = runner.privileged()["objects"]["pot"]
    summary = runner.finalize()
    summary["final_clearance_m"] = float(pot_pos[2]) - 0.05 - 0.85
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    seeds = parser.add_mutually_exclusive_group(required=True)
    seeds.add_argument("--seed", type=int)
    seeds.add_argument("--seeds", nargs="+", type=int)
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument("--output", type=Path)
    outputs.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-render", action="store_true", help="Record only actions and state.")
    args = parser.parse_args()
    if (args.seed is None) != (args.output is None):
        parser.error("pair --seed with --output or --seeds with --output-dir")
    selected = args.seeds if args.seed is None else [args.seed]
    if min(selected) < 0 or len(set(selected)) != len(selected):
        parser.error("seeds must be distinct nonnegative integers")
    episodes = []
    for seed in selected:
        path = args.output or args.output_dir / f"LiftTray_seed{seed}.hdf5"
        episodes.append(collect(seed, path, not args.no_render))
    passed = all(episode["success"] for episode in episodes)
    print(json.dumps({"success": passed, "episodes": episodes}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
