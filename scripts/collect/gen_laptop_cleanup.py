"""Record a privileged two-arm LaptopCleanup demonstration with native PD actions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .common import PrivilegedRunner, side_grasp_quat, top_down_quat
else:
    from common import PrivilegedRunner, side_grasp_quat, top_down_quat


def close_screen(runner: PrivilegedRunner, laptop: np.ndarray) -> None:
    # PartNet 11581's hinge runs along world Y. Enter at the near end of
    # the screen so the wrist can stay outside the laptop during the sweep.
    hinge = laptop + [-0.0605, -0.215, -0.0721]
    quat = side_grasp_quat((-0.55, 0.75, -0.35), (0, 0, 1))
    radius = 0.245

    def arc(angle: float) -> np.ndarray:
        return hinge + radius * np.array([np.sin(angle), 0, np.cos(angle)])

    runner.move_tcp("left", arc(-1.30) + [0, -0.12, 0.055], quat, gripper=0,
                    steps=70, stage="Approach screen", summary="Close the left fingers outside the screen edge")
    runner.move_tcp("left", arc(-1.30), quat, steps=45, stage="Engage screen",
                    summary="Position the closed fingers behind the tilted display")
    for angle in np.linspace(-1.16, 1.54, 18):
        runner.move_tcp("left", arc(angle), quat, steps=10, stage="Close lid",
                        summary="Follow the hinge arc forward and down")
        if float(runner.privileged()["extras"]["laptop_screen_qpos"]) < -1.75:
            break
    clear, _ = runner.tcp_pose("left")
    runner.move_tcp("left", clear + [0, 0, 0.10], quat, steps=40,
                    stage="Clear lid", summary="Lift the left fingers clear of the lid")
    runner.move_tcp("left", laptop + [0.24, -0.24, 0.16], quat, steps=45,
                    stage="Park left arm", summary="Make room for the mouse transfer")
    angle = float(runner.privileged()["extras"]["laptop_screen_qpos"])
    if angle >= -1.0:
        raise RuntimeError(f"Screen stayed open at {angle:.3f} rad")


def mouse_on_lid(runner: PrivilegedRunner) -> bool:
    """Require load-bearing contact with the closed display, clear of the table."""
    supports = set()
    for contact in runner.env.scene.get_contacts():
        names = {body.entity.name for body in contact.bodies}
        if "mouse" in names and any(np.linalg.norm(point.impulse) > 1e-7 for point in contact.points):
            supports.update(names - {"mouse"})
    return "link_0" in supports and "table" not in supports


def place_mouse(runner: PrivilegedRunner, laptop: np.ndarray) -> None:
    def mouse_position() -> np.ndarray:
        return runner.privileged()["objects"]["mouse"][0]

    # Line up with the lid's broad edge. Two partially open fingers distribute
    # the lateral load on the shell while the mouse is supported by the table.
    mouse = mouse_position()
    pos, quat = runner.tcp_pose("right")
    runner.move_tcp("right", pos + [0, 0, 0.085], quat, steps=55, stage="Clear mouse")
    quat = top_down_quat(np.pi / 2)
    guide = mouse + [-0.094, 0, -0.015]
    runner.move_tcp("right", guide + [0, 0, 0.12], quat, gripper=0.6, steps=100,
                    stage="Align with lid", summary="Approach the side of the mouse with spaced fingers")
    runner.move_tcp("right", guide, quat, steps=45, stage="Lower guide")
    for _ in range(20):
        current = mouse_position()
        if current[0] > 0.135:
            break
        guide[0] += min(0.016, 0.142 - current[0])
        guide[1] = current[1]
        runner.move_tcp("right", guide, quat, steps=16, pos_tol=0.005, stage="Align with lid",
                        summary="Slide the mouse into line with the closed lid")
    runner.move_tcp("right", guide + [-0.02, 0, 0.10], quat, steps=40, stage="Clear shell")
    runner.hold(8, stage="Settle on table")
    mouse = mouse_position()

    pos, quat = runner.tcp_pose("right")
    runner.move_tcp("right", pos + [0, 0, 0.09], quat, steps=38, stage="Reorient wrist")
    quat = side_grasp_quat((-0.15, -0.55, -1), (1, 0, 0))
    tip = mouse + [0, 0.065, -0.019]
    runner.move_tcp("right", tip + [0, 0.035, 0.125], quat, gripper=1, steps=100,
                    stage="Approach tapered end", summary="Aim the open pads at the narrow end")
    runner.move_tcp("right", tip + [0, 0.022, 0.055], quat, steps=35, stage="Straddle tip")
    runner.move_tcp("right", tip + [0, 0.009, 0], quat, steps=30, stage="Straddle tip")
    runner.move_tcp("right", tip, quat, gripper=0.78, steps=15, stage="Engage tip",
                    summary="Partially close the inclined fingers around the tapered shell")

    # Follow the measured shell height as the front rides over the lip, then
    # release on the outer strip of the lid before the final centering motion.
    for _ in range(36):
        current = mouse_position()
        if runner.check_success() or current[1] < laptop[1] + 0.172:
            break
        tip[1] -= min(0.016, max(0.004, current[1] - laptop[1] - 0.163))
        tip[0] += (np.clip(current[0] - tip[0], -0.012, 0.012)
                   + np.clip(laptop[0] + 0.11 - current[0], -0.005, 0.005))
        tip[2] = max(mouse[2] - 0.019, current[2] - 0.019)
        runner.move_tcp("right", tip, quat, gripper=0.78, steps=12, pos_tol=0.007,
                        stage="Guide onto lid", summary="Guide the tapered end and follow the mouse up the lip")
    runner.move_tcp("right", tip + [0, 0.025, 0.03], quat, gripper=1, steps=22,
                    stage="Release mouse", summary="Open the fingers and clear the shell")
    if not runner.hold(10, stage="Settle on lid") or not mouse_on_lid(runner):
        raise RuntimeError("The released mouse did not settle on the lid")
    resting = mouse_position()
    # Near the outer corner, push diagonally inward so the whole shell stays
    # supported when the fingers stop. Farther in, a straight push suffices.
    inward = np.clip((resting[0] - laptop[0] - 0.205) / 0.035, 0, 1)
    guide = resting + [inward * 0.10, 0.10, -0.013]
    runner.move_tcp("right", guide + [0, 0.015, 0.035], quat, gripper=0, steps=22,
                    stage="Center mouse", summary="Align the closed fingers behind the resting mouse")
    runner.move_tcp("right", guide, quat, steps=20, stage="Center mouse")
    for offset in np.linspace(-0.002, -0.125, 62):
        runner.move_tcp("right", guide + [inward * offset, offset, 0], quat, steps=2, pos_tol=0.004, stage="Center mouse",
                        summary="Slide the released mouse inward on the closed lid")
        if runner.check_success():
            break
    if not mouse_on_lid(runner):
        raise RuntimeError("The lid is not supporting the mouse at the final pose")


def collect(seed: int, output: Path, render: bool) -> dict:
    runner = PrivilegedRunner("LaptopCleanup", seed, output, record_cameras=render, script_path=__file__)
    try:
        if render and not runner.recorder.record_cameras:
            raise RuntimeError("RGB recording was requested but the renderer is disabled")
        laptop = runner.privileged()["objects"]["laptop"][0]
        close_screen(runner, laptop)
        place_mouse(runner, laptop)
        if not runner.check_success():
            raise RuntimeError("Mouse placement did not reach native success")
        return runner.finalize()
    finally:
        # finalize publishes a bundle. On a rejected attempt, close the same
        # resource stack to discard camera scratch and release the episode.
        runner._resources.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    layout = parser.add_mutually_exclusive_group(required=True)
    layout.add_argument("--seed", type=int)
    layout.add_argument("--seeds", type=int, nargs="+")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path)
    destination.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    if (args.seed is None) != (args.output is None):
        parser.error("Use --seed with --output or --seeds with --output-dir")
    seeds = args.seeds if args.seed is None else [args.seed]
    failures = 0
    for seed in seeds:
        output = args.output or args.output_dir / f"LaptopCleanup_seed{seed}.hdf5"
        try:
            print(json.dumps(collect(seed, output, not args.no_render)), flush=True)
        except RuntimeError as exc:
            print(f"Seed {seed} failed: {exc}", file=sys.stderr, flush=True)
            failures += 1
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
