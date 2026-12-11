"""Privileged xArm7/G2 control through bounded native PD actions.

Positions are world metres, quaternions are wxyz, openings are 0 closed/1 open.
move_tcp and move_both_tcp return measured pose convergence. set_gripper reports
measured opening convergence; hold reports whether the episode remains active.
check_success() reads the native outcome. A terminal or truncated tick ends stepping.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import inspect
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

if not __package__:  # Support "from common import ..." in directly launched collectors.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from uni_robot_agent.integrations.crosseef.adapter import _ik_candidate, _IkRejected
from uni_robot_agent.integrations.crosseef.recorder import TrajectoryRecorder
from uni_robot_agent.integrations.crosseef.tasks import native_episode


def _unit(vector, size=3):
    value = np.asarray(vector, dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all() or np.linalg.norm(value) < 1e-10:
        raise ValueError(f"Expected a finite nonzero {size}-vector")
    return value / np.linalg.norm(value)


def quat_from_axes(x_axis, y_axis, z_axis) -> np.ndarray:
    """World directions of the three TCP axes, as a wxyz rotation."""
    rotation = np.column_stack([_unit(v) for v in (x_axis, y_axis, z_axis)])
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0:
        raise ValueError("Axes must form a right-handed orthonormal basis")
    return np.roll(Rotation.from_matrix(rotation).as_quat(), 1)


def side_grasp_quat(approach_dir, pad_axis_hint=(0, 0, 1)) -> np.ndarray:
    """Aim TCP +Z along approach_dir, projecting the pad hint into its normal plane.

    For a parallel hint, use the world basis axis least aligned with the approach.
    """
    z = _unit(approach_dir)
    hint = _unit(pad_axis_hint)
    if abs(np.dot(z, hint)) > 1 - 1e-10:
        hint = np.eye(3)[np.argmin(np.abs(z))]
    y = _unit(hint - z * np.dot(z, hint))
    return quat_from_axes(np.cross(y, z), y, z)


def top_down_quat(pad_yaw=0.0) -> np.ndarray:
    """TCP +Z down, pad Y at pad_yaw radians measured from world +X toward +Y."""
    return side_grasp_quat((0, 0, -1), (np.cos(pad_yaw), np.sin(pad_yaw), 0))


class PrivilegedRunner:
    max_joint_step = 0.10
    _sides = ("left", "right")

    def __init__(self, task_name, seed, output_hdf5, record_cameras=True, max_steps=1200, script_path=None):
        if seed < 0 or max_steps < 1:
            raise ValueError("Expected nonnegative seed and positive horizon")
        if script_path is None:
            caller = Path(inspect.stack(context=0)[1].filename)
            script_path = caller if caller.is_file() else None
        self._script = Path(script_path).resolve() if script_path else None
        self._resources = ExitStack()
        self._done = False
        self._summary = None
        self._finalizing = False
        try:
            self.env = self._resources.enter_context(native_episode(task_name, seed, max_steps, render=record_cameras))
            self._agents = {side: getattr(self.env.agent, side) for side in self._sides}
            self._indices, self._bounds, self._tcp, self._models = {}, {}, {}, {}
            self._neutral, self._targets, self._last, self._opening, self._desired_opening = {}, {}, {}, {}, {}
            for side, agent in self._agents.items():
                robot = agent.robot
                indices = np.asarray(agent.controller.active_joint_indices, dtype=int)
                if indices.shape != (8,):
                    raise ValueError(f"{side} requires seven arm joints and one G2 drive joint")
                self._indices[side] = indices
                self._bounds[side] = agent.get_physical_action_bounds()
                self._tcp[side] = next(i for i, link in enumerate(robot.get_links()) if link.name == "link_tcp")
                self._models[side] = robot.create_pinocchio_model()
                self._neutral[side] = robot.get_qpos().copy()
                self._targets[side] = self._neutral[side][indices[:7]].copy()
                self._last[side] = self._targets[side].copy()
                self._opening[side] = self._measured_opening(side)
                self._desired_opening[side] = self._opening[side]
            self.recorder = TrajectoryRecorder(self.env, output_hdf5, task=task_name, seed=seed,
                                               mode="privileged", record_cameras=record_cameras, script_path=script_path)
            self._resources.callback(self.recorder.discard)
        except BaseException:
            self._resources.close()
            raise

    @contextmanager
    def _event(self, primitive, stage, summary):
        if self._finalizing:
            raise RuntimeError("The episode is finalizing")
        start = self.recorder.total_steps
        line = next((frame.lineno for frame in inspect.stack(context=0)
                     if Path(frame.filename).resolve() == self._script), None)
        code = self.recorder.script_source[line - 1] if line is not None else ""
        try:
            yield
        finally:
            self.recorder.add_event(start, stage=stage or primitive, kind="script_line",
                                    line_no=line, code=code, summary=summary or primitive.replace("_", " "))

    def tcp_pose(self, side) -> tuple[np.ndarray, np.ndarray]:
        with self._event("tcp_pose", "", f"Read {side} TCP pose"):
            return self._tcp_pose(side)

    def _tcp_pose(self, side):
        pose = self._agents[side].robot.get_links()[self._tcp[side]].pose
        return pose.p.copy(), pose.q.copy()

    def privileged(self) -> dict:
        with self._event("privileged", "", "Read object state"):
            return self.env.get_privileged_info()

    def check_success(self) -> bool:
        if self._summary is not None:
            return self._summary["success"]
        with self._event("check_success", "", "Check native task success"):
            return bool(self.env._check_success())

    def solve_arm_ik(self, side, pos, quat_wxyz, q0=None) -> np.ndarray:
        """Return an in-bounds seven-joint solution; no motion or drive target changes."""
        with self._event("solve_arm_ik", "", f"Solve {side} inverse kinematics"):
            return self._solve_arm_ik(side, pos, quat_wxyz, q0)

    def _solve_arm_ik(self, side, pos, quat_wxyz, q0=None):
        import sapien

        robot = self._agents[side].robot
        current = np.asarray(robot.get_qpos(), dtype=float)
        indices = self._indices[side][:7]
        lo, hi = self._bounds[side]
        pos = np.asarray(pos, dtype=float)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError("Expected a finite world XYZ position")
        target = robot.get_root_pose().inv() * sapien.Pose(pos, _unit(quat_wxyz, size=4))
        seeds = [current]
        if q0 is not None:
            seed = np.array(current, copy=True)
            supplied = np.asarray(q0, dtype=float)
            if supplied.shape not in {(7,), seed.shape} or not np.isfinite(supplied).all():
                raise ValueError("q0 must be a finite arm or full articulation vector")
            seed[indices] = supplied if supplied.shape == (7,) else supplied[indices]
            seeds.insert(0, seed)
        # Home and mid-limit seeds also cover a singular or limit-blocked current branch.
        middle = current.copy()
        middle[indices] = (lo[:7] + hi[:7]) / 2
        for seed in [*seeds, self._neutral[side], middle]:
            try:
                return _ik_candidate(side, self._models[side], self._tcp[side], target, seed,
                                     current, indices, lo[:7], hi[:7])
            except _IkRejected as exc:
                rejection = exc
        raise rejection

    def _measured_opening(self, side):
        lo, hi = self._bounds[side]
        drive = self._agents[side].robot.get_qpos()[self._indices[side][-1]]
        return float(np.clip((hi[-1] - drive) / (hi[-1] - lo[-1]), 0, 1))

    def _set_openings(self, requested):
        values = {side: float(value) for side, value in requested.items() if value is not None}
        if not all(0 <= value <= 1 for value in values.values()):
            raise ValueError("Gripper opening must be in [0, 1]")
        self._desired_opening.update(values)

    @staticmethod
    def _check_motion_args(steps, *tolerances):
        if not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        if not all(np.isfinite(tol) and tol >= 0 for tol in tolerances):
            raise ValueError("Motion tolerances must be finite and nonnegative")

    def _tick(self):
        actions = []
        joint_commands, openings = {}, {}
        for side, agent in self._agents.items():
            lo, hi = self._bounds[side]
            measured = agent.robot.get_qpos()[self._indices[side][:7]]
            goal = np.clip(self._targets[side], measured - self.max_joint_step, measured + self.max_joint_step)
            previous = self._last[side]
            joints = np.clip(goal, previous - self.max_joint_step, previous + self.max_joint_step)
            joints = np.clip(joints, lo[:7], hi[:7])
            joint_commands[side] = joints
            openings[side] = self._opening[side] + float(
                np.clip(self._desired_opening[side] - self._opening[side], -.10, .10))
            drive = lo[-1] + (hi[-1] - lo[-1]) * openings[side]
            actions.append(agent.policy_action_from_physical(np.r_[joints, drive]))
        _, _, terminated, truncated, _ = self.recorder.step(np.concatenate(actions))
        self._last.update(joint_commands)
        self._opening.update(openings)
        self._done = bool(terminated or truncated)

    def _advance(self, steps, reached=None) -> bool:
        for _ in range(steps):
            if self._done:
                break
            self._tick()
            if reached is not None and reached():
                return True
        return bool(reached()) if reached is not None else not self._done

    def _pose_reached(self, side, pos, quat, pos_tol, rot_tol):
        p, q = self._tcp_pose(side)
        error = 2 * np.arccos(np.clip(abs(np.dot(q, _unit(quat, size=4))), 0, 1))
        return np.linalg.norm(p - pos) <= pos_tol and error <= rot_tol

    def move_tcp(self, side, target_pos, target_quat_wxyz, gripper=None, steps=25,
                 pos_tol=0.008, rot_tol=0.05, stage="", summary="", hold_other=True):
        with self._event("move_tcp", stage, summary):
            if self._done:
                return False
            self._check_motion_args(steps, pos_tol, rot_tol)
            goal = self._solve_arm_ik(side, target_pos, target_quat_wxyz)
            self._set_openings({side: gripper})
            self._targets[side] = goal
            if hold_other:
                other = "right" if side == "left" else "left"
                self._targets[other] = self._agents[other].robot.get_qpos()[self._indices[other][:7]].copy()
            return self._advance(steps, lambda: self._pose_reached(
                side, target_pos, target_quat_wxyz, pos_tol, rot_tol)
                and (gripper is None or abs(self._opening[side] - gripper) < 1e-6))

    def move_both_tcp(self, left_pos, left_quat, right_pos, right_quat, left_gripper=None,
                      right_gripper=None, steps=30, pos_tol=0.008, stage="", summary=""):
        with self._event("move_both_tcp", stage, summary):
            if self._done:
                return False
            self._check_motion_args(steps, pos_tol)
            poses = {"left": (left_pos, left_quat), "right": (right_pos, right_quat)}
            goals = {side: self._solve_arm_ik(side, *pose) for side, pose in poses.items()}
            self._set_openings({"left": left_gripper, "right": right_gripper})
            self._targets.update(goals)
            return self._advance(steps, lambda: all(
                self._pose_reached(side, *pose, pos_tol, .05)
                and abs(self._opening[side] - self._desired_opening[side]) < 1e-6
                for side, pose in poses.items()))

    def set_gripper(self, side_or_both, opening, steps=15, stage="", summary=""):
        with self._event("set_gripper", stage, summary):
            self._check_motion_args(steps)
            sides = self._sides if side_or_both == "both" else (side_or_both,)
            if side_or_both not in ("left", "right", "both"):
                raise ValueError("Expected left, right, or both")
            opening = float(opening)
            self._set_openings(dict.fromkeys(sides, opening))
            self._targets.update(self._last)
            return self._advance(steps, lambda: all(
                abs(self._opening[side] - opening) < 1e-6 and
                abs(self._measured_opening(side) - opening) <= .05 for side in sides))

    def hold(self, steps=10, stage="", summary=""):
        with self._event("hold", stage, summary):
            self._check_motion_args(steps)
            self._targets.update(self._last)
            return self._advance(steps)

    def finalize(self) -> dict:
        if self._summary is None:
            if not self._finalizing:
                with self._event("finalize", "", "Save episode bundle"):
                    self._finalizing = True
            self._summary = self.recorder.save()
            self._resources.close()
            self._models.clear()
            self._agents.clear()
            self.env = None
            self.recorder.env = None
        return dict(self._summary)
