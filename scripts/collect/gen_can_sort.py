"""Record a right-red, then left-blue CanSortDual demonstration."""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .common import PrivilegedRunner, side_grasp_quat
else:
    from common import PrivilegedRunner, side_grasp_quat


class PlacementError(RuntimeError):
    """The measured grasp or placement did not meet the demonstration criteria."""


def check_upright(runner: PrivilegedRunner, can: str, limit_degrees: float = 8) -> None:
    _, quat = runner.privileged()["objects"][can]
    upright = Rotation.from_quat(np.roll(quat, -1)).as_matrix()[2, 2]
    if upright < np.cos(np.deg2rad(limit_degrees)):
        raise PlacementError(f"{can} tilted {np.degrees(np.arccos(np.clip(upright, -1, 1))):.1f} degrees")


def sort_can(runner: PrivilegedRunner, side: str, color: str,
             ticks: int, preload: float, depth: float, arc_height: float = 0.0) -> None:
    can, box = f"{color}_can", f"{color}_box"
    home, home_quat = runner.tcp_pose(side)
    objects = runner.privileged()["objects"]
    center, bin_center = objects[can][0], objects[box][0]
    # Both bases face -X. The right base is at +Y and the left base at -Y.
    # A slight upward pitch keeps the can seated against the finger pads.
    axis = np.array([-1.0, 0.0, 0.05])
    quat = side_grasp_quat(axis, (0, -1, 0))
    grasp = center + depth * axis
    move = partial(runner.move_tcp, side, target_quat_wxyz=quat)
    if not move(grasp - 0.09 * axis, gripper=1.0, steps=100, pos_tol=0.005,
                stage=f"{color}_approach", summary=f"Align the open {side} gripper beside the {color} can"):
        raise PlacementError(f"{side} arm could not approach {can}")
    if not move(grasp, gripper=1.0, steps=100, pos_tol=0.005, stage=f"{color}_align",
                summary=f"Slide the pads around the middle of the {color} can"):
        raise PlacementError(f"{side} arm could not align with {can}")

    runner.set_gripper(side, 0.55, steps=35, stage=f"{color}_preclose",
                       summary=f"Bring both pads close to the {color} can")
    runner.hold(24, stage=f"{color}_pause", summary="Let the finger drives settle")
    runner.set_gripper(side, 0.520, steps=15, stage=f"{color}_grasp",
                       summary=f"Pinch the {color} can with a light preload")
    runner.hold(40, stage=f"{color}_secure", summary=f"Maintain the pinch at the middle of the {color} can")
    start = runner.tcp_pose(side)[0]
    lifted = grasp + [0, 0, 0.10]
    for fraction in np.linspace(0.04, 1, 25):
        move(start + fraction * (lifted - start), gripper=0.520, steps=2, pos_tol=0.003,
             stage=f"{color}_lift", summary=f"Lift the {color} can clear of the bin rim")
    runner.hold(20, stage=f"{color}_steady", summary=f"Steady the {color} can before carrying it")

    above = lifted.copy()
    above[:2] = bin_center[:2] + depth * axis[:2]
    for t in np.linspace(0, 1, ticks):
        # Smooth acceleration keeps the pads from rolling the can out of the grasp.
        fraction = t**3 * (10 - 15 * t + 6 * t * t)
        opening = np.clip(runner._measured_opening(side) - preload, 0.46, 0.54)
        pos = lifted.copy()
        pos[:2] = (1 - fraction) * lifted[:2] + fraction * above[:2]
        if side == "left":
            # Swing behind and above the placed red can as we cross the red bin.
            arc = np.sin(np.pi * fraction) ** 2
            pos[0] -= 0.07 * arc
            pos[2] += arc_height * arc
        move(pos, gripper=opening, steps=1, stage=f"{color}_carry",
             summary=f"Carry the upright {color} can across to its matching bin")
        if runner.privileged()["objects"][can][0][2] < bin_center[2] + 0.115:
            raise PlacementError(f"{side} lost {can} at {fraction:.0%} of the transfer")
    carried = runner.privileged()["objects"][can][0]
    start = runner.tcp_pose(side)[0]
    # Target a 16 mm gap above the floor (bin origin - 10 mm), accounting
    # for the measured grip height of the upright 180 mm can.
    release = start.copy()
    release[2] += bin_center[2] + 0.096 - carried[2]
    for t in np.linspace(0, 1, 35):
        opening = np.clip(runner._measured_opening(side) - preload, 0.46, 0.54)
        move(start + t * (release - start), gripper=opening, steps=1, stage=f"{color}_lower",
             summary=f"Lower the {color} can gently inside its bin")
        if side == "left" and runner.privileged()["objects"][can][0][2] <= bin_center[2] + 0.102:
            break
    # Drive lag and tiny changes in pad contact affect the actual release height.
    for _ in range(35):
        delta = runner.privileged()["objects"][can][0] - bin_center
        if delta[2] <= 0.105:
            break
        release[2] -= 0.001
        opening = np.clip(runner._measured_opening(side) - preload, 0.46, 0.54)
        move(release, gripper=opening, steps=1, stage=f"{color}_lower",
             summary=f"Ease the {color} can down to the bin floor")
    delta = runner.privileged()["objects"][can][0] - bin_center
    if abs(delta[0]) > 0.09 or abs(delta[1]) > 0.07 or not 0.075 <= delta[2] <= 0.105:
        raise PlacementError(f"Unsafe release position for {can}: {delta}")
    check_upright(runner, can, limit_degrees=16)
    if runner.check_success():
        raise PlacementError(f"Native success preceded the release of {can}")
    runner.set_gripper(side, 1.0, steps=18 if side == "right" else 1, stage=f"{color}_release",
                       summary=f"Open the {side} gripper and let the {color} can settle")
    if runner.check_success():
        return  # The native environment terminates on the first successful tick.
    clear = runner.tcp_pose(side)[0] + [0.08, 0, 0.025]
    move(clear, gripper=1.0, steps=70, stage=f"{color}_withdraw",
         summary=f"Withdraw the open pads from the {color} can")
    if runner.check_success():
        return
    if not runner.move_tcp(side, home, home_quat, gripper=1.0, steps=100,
                           stage=f"{color}_retract", summary=f"Lift and retract the {side} arm"):
        raise PlacementError(f"{side} arm did not retract")
    runner.hold(8, stage=f"{color}_settle", summary=f"Hold while the {color} can settles")
    check_upright(runner, can)
    rest = runner.privileged()["objects"][can][0] - bin_center
    if abs(rest[0]) > 0.09 or abs(rest[1]) > 0.07 or abs(rest[2] - 0.08) > 0.009:
        raise PlacementError(f"{can} did not settle inside {box}: {rest}")


def collect(seed: int, output: Path, render: bool) -> dict:
    # Probe complete, independent episodes with the same native seed. A failed
    # pinch has no effect on the scene or the recording of the next attempt.
    # Each candidate specifies transfer duration, pad preload and insertion
    # depth. Left candidates also specify the height of the arc over the red bin.
    right_profiles = (
        (200, .005, .034), (110, .004, .034), (350, .0035, .030), (418, .004, .030),
    )
    left_profiles = (
        (350, .004, .034, .12), (350, .004, .034, .075),
        (350, .004, .034, .19), (350, .005, .030, .075),
    )

    @contextmanager
    def episode(cameras: bool) -> Iterator[PrivilegedRunner]:
        runner = PrivilegedRunner("CanSortDual", seed, output, record_cameras=cameras,
                                  max_steps=2000, script_path=__file__)
        try:
            yield runner
        finally:
            # PrivilegedRunner owns both the native scene and the unpublished camera spool.
            runner._resources.close()

    def place_blue(runner: PrivilegedRunner, profile: tuple[int, float, float, float]) -> None:
        sort_can(runner, "left", "blue", *profile)
        if not runner.check_success():
            raise PlacementError("Both cans must be inside their matching bins")
        for name in ("red_can", "blue_can"):
            check_upright(runner, name)

    last_error = None
    for right in right_profiles:
        for left in left_profiles:
            with episode(False) as preview:
                try:
                    sort_can(preview, "right", "red", *right)
                except PlacementError as exc:
                    last_error = exc
                    break
                try:
                    place_blue(preview, left)
                except PlacementError as exc:
                    last_error = exc
                    continue
                if not render:
                    return preview.finalize()
            with episode(True) as recorded:
                if not recorded.recorder.record_cameras:
                    raise RuntimeError("Enable the renderer for three-camera collection")
                sort_can(recorded, "right", "red", *right)
                place_blue(recorded, left)
                return recorded.finalize()
    raise PlacementError(f"No upright, released demonstration for seed {seed}") from last_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    starts = parser.add_mutually_exclusive_group(required=True)
    starts.add_argument("--seed", type=int)
    starts.add_argument("--seeds", nargs="+", type=int)
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--output", type=Path)
    targets.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    if (args.seed is None) != (args.output is None):
        parser.error("Use --seed with --output, or --seeds with --output-dir")
    seeds = args.seeds if args.seed is None else [args.seed]
    for seed in seeds:
        output = args.output or args.output_dir / f"CanSortDual_seed{seed}.hdf5"
        print(json.dumps(collect(seed, output, not args.no_render)), flush=True)


if __name__ == "__main__":
    main()
