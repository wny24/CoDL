"""Collect a two-arm upper-to-lower grasp transfer of the Handover can."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .common import PrivilegedRunner, side_grasp_quat
else:
    from common import PrivilegedRunner, side_grasp_quat


class HandoverIncomplete(RuntimeError):
    """The payload or gripper did not reach the required transfer state."""


def can_pose(runner: PrivilegedRunner) -> tuple[np.ndarray, np.ndarray]:
    position, quat = runner.privileged()["objects"]["payload"]
    return position, Rotation.from_quat(np.roll(quat, -1)).as_matrix()[:, 2]


def loaded_pads(runner: PrivilegedRunner, side: str) -> set[str]:
    fingers = {link.entity for link in getattr(runner.env.agent, side).robot.get_links()
               if link.name in {"left_finger", "right_finger"}}
    touching = set()
    for contact in runner.env.scene.get_contacts():
        bodies = {body.entity for body in contact.bodies}
        if runner.env.payload.actor in bodies and any(np.linalg.norm(p.impulse) > 1e-6 for p in contact.points):
            touching.update(fingers & bodies)
    return {entity.name for entity in touching}


def confirm_grasp(runner: PrivilegedRunner, side: str, stage: str) -> None:
    touching = loaded_pads(runner, side)
    if len(touching) != 2:
        raise HandoverIncomplete(f"{side} has {len(touching)} loaded pads on the can at {stage}")
    pos, _ = can_pose(runner)
    runner.recorder.add_event(runner.recorder.total_steps, stage=stage, kind="contact",
                              summary=f"Both {side} pads contact the airborne can",
                              telemetry={"side": side, "payload_xyz": pos.tolist(),
                                         "pads": sorted(touching)})


def pinch(runner: PrivilegedRunner, side: str, part: str) -> None:
    runner.set_gripper(side, .55, steps=30, stage=f"preclose_{part}")
    runner.hold(15, stage=f"steady_{part}")
    runner.set_gripper(side, .515, steps=15, stage=f"grasp_{part}")
    runner.hold(20, stage=f"secure_{part}")


def preload(runner: PrivilegedRunner, side: str) -> float:
    return float(np.clip(runner._measured_opening(side) - .005, .46, .54))


def smooth_fractions(ticks: int) -> np.ndarray:
    t = np.linspace(0, 1, ticks)
    return t**3 * (10 - 15 * t + 6 * t**2)


def carry(runner: PrivilegedRunner, side: str, end: np.ndarray,
          quat: np.ndarray, ticks: int, stage: str) -> None:
    start = runner.tcp_pose(side)[0]
    for fraction in smooth_fractions(ticks):
        opening = preload(runner, side)
        runner.move_tcp(side, start + fraction * (end - start), quat,
                        gripper=opening, steps=1, hold_other=False, stage=stage)


def handover(runner: PrivilegedRunner) -> None:
    objects = runner.privileged()["objects"]
    start, target = (objects[name][0] for name in ("start_bin", "target_bin"))
    payload = objects["payload"][0]
    # Choose the assignment with the shortest combined reach to the two bins.
    homes = {side: runner.tcp_pose(side)[0] for side in ("left", "right")}
    source, receiver = min(
        (("left", "right"), ("right", "left")),
        key=lambda sides: np.linalg.norm(homes[sides[0]] - start)
        + np.linalg.norm(homes[sides[1]] - target),
    )
    toward = np.sign(target[1] - start[1])
    give_dir = np.array([-1., 0., .40])
    take_dir = np.array([-np.cos(.86), -np.sin(.86) * toward, .55])
    give_q = side_grasp_quat(give_dir, (-give_dir[1], give_dir[0], 0))
    take_q = side_grasp_quat(take_dir, (-take_dir[1], take_dir[0], 0))

    # link_tcp is ahead of the G2 pad centers along its local +Z.
    pad_offset = .034
    upper = payload + [0, 0, .055] + pad_offset * give_dir
    runner.move_tcp(source, upper - .10 * give_dir, give_q, gripper=1.,
                    steps=90, stage="approach", summary="Open the source gripper above the start bin")
    runner.move_tcp(source, upper, give_q, gripper=1., steps=50,
                    stage="align_upper", summary="Align the pads around the upper half of the can")
    pinch(runner, source, "upper")
    carry(runner, source, upper + [0, 0, .17], give_q, 95, "lift")

    center = (start + target) / 2
    center[0] += .14
    center[2] = 1.16
    current, _ = can_pose(runner)
    if current[2] < payload[2] + .11:
        raise HandoverIncomplete(f"{source} lift displaced the can by {current[2] - payload[2]:.3f} m vertically")
    exchange = runner.tcp_pose(source)[0] + center - current
    carry(runner, source, exchange, give_q, 170, "carry_to_center")
    current, axis = can_pose(runner)
    if np.linalg.norm(current - center) > .055:
        raise HandoverIncomplete(f"{source} missed the exchange point with the can at {current}")
    lower = current - .064 * axis + pad_offset * take_dir
    runner.move_tcp(receiver, lower - .13 * take_dir, take_q, gripper=1., steps=90, hold_other=False,
                    stage="approach_lower", summary="Approach the exposed lower half from the other table")
    current, axis = can_pose(runner)
    lower = current - .064 * axis + pad_offset * take_dir
    runner.move_tcp(receiver, lower, take_q, gripper=1., steps=40, hold_other=False,
                    stage="align_lower", summary="Slide the open receiver pads around the lower half")
    pinch(runner, receiver, "lower")
    for _ in range(24):
        if len(loaded_pads(runner, receiver)) == 2 and len(loaded_pads(runner, source)) == 2:
            break
        runner.hold(1, stage="settle_dual_grasp")
    confirm_grasp(runner, source, "source_support")
    confirm_grasp(runner, receiver, "dual_support")
    runner.set_gripper(source, 1., steps=18, stage="release_upper", summary="Release the upper half")
    runner.move_tcp(source, exchange - .17 * give_dir + [0, 0, .06], give_q, gripper=1.,
                    steps=50, stage="withdraw_source", summary="Withdraw the open source hand")
    received, _ = can_pose(runner)
    if np.linalg.norm(received - center) > .055:
        raise HandoverIncomplete(f"{receiver} lost the can at the exchange point: {received}")

    if loaded_pads(runner, source) or runner._measured_opening(source) < .9:
        raise HandoverIncomplete("The source hand did not release and clear the can")
    confirm_grasp(runner, receiver, "receiver_support")

    # Follow the measured can-to-TCP offset to the mouth of the destination.
    start_tcp = runner.tcp_pose(receiver)[0]
    offset = start_tcp - received
    destination = target + [0, 0, .245]
    release = False
    # Native termination uses the lower-quarter point and has no upper Z bound.
    # Start opening while the receiver is still moving over the near rim.
    for fraction in smooth_fractions(180):
        current, axis = can_pose(runner)
        lower_quarter = current - .0625 * axis
        if toward * (target[1] - lower_quarter[1]) < .114:
            release = True
        opening = 1.0 if release else preload(runner, receiver)
        runner.move_tcp(receiver, start_tcp + fraction * (destination + offset - start_tcp),
                        take_q, gripper=opening, steps=1, hold_other=False,
                        stage="release_lower" if release else "carry_to_target")
        if runner.check_success():
            if not release:
                raise HandoverIncomplete("The can entered the target before release")
            runner.recorder.add_event(
                runner.recorder.total_steps, stage="bin_entry", kind="outcome",
                summary="Can entered the target footprint during receiver release",
                telemetry={"receiver_opening": runner._measured_opening(receiver),
                           "receiver_pads": sorted(loaded_pads(runner, receiver))},
            )
            return
    raise HandoverIncomplete(f"Destination release={release}, can at {can_pose(runner)[0]}")


def collect(seed: int, output: Path, render: bool) -> dict:
    runner = PrivilegedRunner("Handover", seed, output, record_cameras=render, script_path=__file__)
    try:
        if render and not runner.recorder.record_cameras:
            raise RuntimeError("RGB collection requires the renderer")
        handover(runner)
        return {**runner.finalize(), "handover_completed": True}
    except HandoverIncomplete as exc:
        return {"seed": seed, "total_steps": runner.recorder.total_steps, "success": False,
                "handover_completed": False, "error": str(exc)}
    finally:
        runner._resources.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    seeds = parser.add_mutually_exclusive_group(required=True)
    seeds.add_argument("--seed", type=int)
    seeds.add_argument("--seeds", type=int, nargs="+")
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument("--output", type=Path)
    outputs.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    if (args.seed is None) != (args.output is None):
        parser.error("pair --seed with --output or --seeds with --output-dir")
    jobs = ([(args.seed, args.output)] if args.seed is not None else
            [(seed, args.output_dir / f"Handover_seed{seed}.hdf5") for seed in args.seeds])
    passed = True
    for seed, output in jobs:
        result = collect(seed, output, render=not args.no_render)
        print(json.dumps(result), flush=True)
        passed &= result["success"] and result["handover_completed"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
