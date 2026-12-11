"""One native pre-step trajectory and its metadata/timeline sidecars per episode."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

from .tasks import ROBOT, TASKS, load_native, task_name

CAMERA_KEYS = {
    "base_camera": "rgb_global",
    "left_wrist_camera": "rgb_left_wrist",
    "right_wrist_camera": "rgb_right_wrist",
}


@contextmanager
def bundle_lock(directory: Path, *, exclusive: bool):
    """Coordinate the short publication/open interval on the local episode filesystem."""
    import fcntl

    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


def _publish(directory: Path, metadata: Path, timeline: Path, hdf5: Path) -> None:
    # Hold the directory lock only for renames. Independent collectors can compress
    # concurrently, including when several stems share an output directory.
    with bundle_lock(hdf5.parent, exclusive=True):
        previous = directory / "previous"
        previous.mkdir()
        for sidecar in (metadata, timeline):
            if sidecar.exists():
                os.link(sidecar, previous / sidecar.name)
        if hdf5.exists():
            os.replace(hdf5, previous / "trajectory")
        published = []
        try:
            for staged, dest in (("metadata", metadata), ("timeline", timeline), ("trajectory", hdf5)):
                os.replace(directory / staged, dest)
                published.append(dest)
        except BaseException:
            for dest in reversed(published):
                backup = previous / dest.name
                if backup.exists():
                    os.replace(backup, dest)
                else:
                    dest.unlink(missing_ok=True)
            if (previous / "trajectory").exists():
                os.replace(previous / "trajectory", hdf5)
            raise


@dataclass
class _StoredFrame:
    """Read only this frame when the native writer requests its next RGB chunk."""
    dataset: Any
    index: int

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.dataset[self.index], dtype=dtype)


class TrajectoryRecorder:
    """Own the recording cameras and one immutable bundle after save().

    step(action) wraps exactly one env.step. For an external stepping loop, call
    capture_pre_step() first, then record_step(action, reward, terminated, truncated).
    Timeline ranges are zero-based and half-open. Source line numbers are one-based.
    """

    def __init__(
        self, env, output_hdf5: str | Path, *, task: str, seed: int,
        mode: Literal["direct", "privileged"], record_cameras: bool = True,
        script_path: str | Path | None = None, width: int = 640, height: int = 480,
        fovy_deg: float = 60.0, near: float = 0.05, far: float = 10.0,
        hdf5_rgb_compression: str = "lzf",
    ):
        import h5py
        if "cross_eef_sim" not in sys.modules:
            load_native()
        from cross_eef_sim.dataset import trajectory_hdf5

        if mode not in {"direct", "privileged"}:
            raise ValueError("mode must be direct or privileged")
        self.env = env
        self.output_hdf5 = Path(output_hdf5)
        self.task = task_name(task)
        self.seed = seed
        self.mode = mode
        self.script_path = Path(script_path) if script_path else None
        self.script_source = self.script_path.read_text(encoding="utf-8").splitlines() if self.script_path else []
        if self.script_path is not None:
            root = Path(__file__).resolve().parents[3]
            if self.script_path.resolve().is_relative_to(root):
                self.script_path = self.script_path.resolve().relative_to(root)
        self._writer = trajectory_hdf5
        self.record_cameras = record_cameras and os.environ.get(
            "CROSS_EEF_SIM_NO_RENDER", "").lower() not in {"1", "true", "on", "yes"}
        self._args = SimpleNamespace(
            record_cameras=self.record_cameras, camera_width=width, camera_height=height,
            camera_fovy_deg=fovy_deg, camera_near=near, camera_far=far,
            global_cam_pos=(-0.95, 0.0, 1.65), global_look_at=(0.0, 0.0, 0.90),
            hand_camera_link="xarm_gripper_base_link", hand_cam_offset_xyz=(-0.06, 0.0, 0.02),
            hdf5_rgb_compression=hdf5_rgb_compression, hdf5_rgb_chunk_frames=1,
        )
        self._obs: list[dict] = []
        self._actions: list[np.ndarray] = []
        self._privileged: list[dict] = []
        self._rewards: list[float] = []
        self._terminated: list[bool] = []
        self._truncated: list[bool] = []
        self._success: list[bool] = []
        self._events: list[dict] = []
        self._pending = None
        self._summary: dict | None = None
        self._closed = False
        self._interrupted = False
        self._resources = ExitStack()
        self._cameras: dict[str, Any] = {}
        self._mounts: dict[str, str] = {}
        self._rgb: dict[str, Any] = {}
        if self.record_cameras:
            try:
                self._setup_cameras()
                self.output_hdf5.parent.mkdir(parents=True, exist_ok=True)
                scratch = self._resources.enter_context(TemporaryFile(dir=self.output_hdf5.parent))
                spool = self._resources.enter_context(h5py.File(scratch, "w"))
                for name in self._cameras:
                    self._rgb[name] = spool.create_dataset(
                        name, shape=(0, height, width, 3), maxshape=(None, height, width, 3),
                        chunks=(1, height, width, 3), compression="lzf", dtype="uint8")
            except BaseException:
                self.discard()
                raise

    def _setup_cameras(self):
        from .adapter import camera_pose

        a = self._args
        optics = (a.camera_width, a.camera_height, np.deg2rad(a.camera_fovy_deg),
                  a.camera_near, a.camera_far)
        scene = self.env.scene
        camera = scene.add_camera("base_camera", *optics)
        self._resources.callback(scene.remove_camera, camera)
        camera.set_pose(camera_pose(a.global_cam_pos, a.global_look_at))
        self._cameras["base_camera"] = camera
        local_pose = camera_pose(a.hand_cam_offset_xyz, (0, 0, 0.22))
        a.hand_cam_quat_wxyz = local_pose.q.tolist()
        for side in ("left", "right"):
            robot = getattr(self.env.agent, side).robot
            links = {link.name: link for link in robot.get_links()}
            link = links.get(a.hand_camera_link) or links["link7"]
            name = f"{side}_wrist_camera"
            camera = scene.add_mounted_camera(name, link.entity, local_pose, *optics)
            # A mounted camera shares the robot link's entity. Detach only its component.
            self._resources.callback(link.entity.remove_component, camera)
            self._mounts[name] = link.name
            self._cameras[name] = camera

    @property
    def total_steps(self) -> int:
        return len(self._actions)

    def capture_pre_step(self) -> None:
        if self._closed or self._interrupted or self._summary is not None or self._pending is not None:
            raise RuntimeError("Cannot start another recording step")
        obs = {}
        for side in ("left", "right"):
            robot = getattr(self.env.agent, side).robot
            obs[f"{side}_qpos"] = np.array(robot.get_qpos(), dtype=np.float32, copy=True)
            obs[f"{side}_qvel"] = np.array(robot.get_qvel(), dtype=np.float32, copy=True)
        info = deepcopy(self.env.get_privileged_info())
        if self.record_cameras:
            self.env.scene.update_render()
            index = self.total_steps
            for name, camera in self._cameras.items():
                camera.take_picture()
                color = np.asarray(camera.get_picture("Color"))[..., :3]
                dataset = self._rgb[name]
                dataset.resize(index + 1, axis=0)
                dataset[index] = (np.clip(color, 0, 1) * 255).astype(np.uint8)
                obs[CAMERA_KEYS[name]] = _StoredFrame(dataset, index)
        self._pending = obs, info

    def record_step(self, action, reward: float, terminated: bool, truncated: bool) -> None:
        if self._pending is None:
            raise RuntimeError("Missing pre-step capture")
        action = np.array(action, dtype=np.float32, copy=True)
        if action.shape != (16,) or not np.isfinite(action).all() or not np.isfinite(reward):
            raise ValueError("Expected a finite 16D action and reward")
        success = bool(self.env._check_success())
        obs, info = self._pending
        self._obs.append(obs)
        self._privileged.append(info)
        self._actions.append(action)
        self._rewards.append(float(reward))
        self._terminated.append(bool(terminated))
        self._truncated.append(bool(truncated))
        self._success.append(success)
        self._pending = None
        if self.mode == "direct":
            self.add_event(self.total_steps - 1, stage="control", kind="action",
                           summary="Execute direct arm and gripper targets")

    def step(self, action):
        action = np.array(action, dtype=np.float32, copy=True)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError("Expected a finite 16D action")
        self.capture_pre_step()
        try:
            result = self.env.step(action)
            _, reward, terminated, truncated, _ = result
            self.record_step(action, reward, terminated, truncated)
        except BaseException:
            # The native step may have advanced partially. Keep only the confirmed prefix.
            self._interrupted = True
            self._pending = None
            raise
        return result

    def add_event(self, step_start: int, *, stage: str, kind: str, summary: str,
                  line_no: int | None = None, code: str = "", telemetry: dict | None = None) -> None:
        if self._closed or self._summary is not None or not 0 <= step_start <= self.total_steps:
            raise ValueError("Invalid timeline event")
        self._events.append(dict(step_start=step_start, step_end=self.total_steps,
                                 stage=stage, kind=kind, line_no=line_no, code=code,
                                 summary=summary, telemetry=telemetry or {}))

    def save(self) -> dict:
        if self._summary is not None:
            return dict(self._summary)
        if self._pending is not None or self._closed:
            raise RuntimeError("Cannot save an incomplete step or a discarded recorder")
        from cross_eef_sim.dataset.privileged_info import summarize_privileged_schema

        path = self.output_hdf5
        native = TASKS[self.task][0]
        success = bool(self._success and self._success[-1])
        timeline = dict(schema="codl/timeline/v1", mode=self.mode, task=self.task, native_task=native,
                        seed=self.seed, control_freq=float(self.env.control_freq), success=success,
                        total_steps=self.total_steps, script_path=str(self.script_path) if self.script_path else None,
                        script_source=self.script_source, events=self._events)
        doc = self._writer.build_metadata_document(
            task=native, seed=self.seed, control_freq=self.env.control_freq,
            controller=self.env.controller_type, horizon=self.env.horizon, robot_combination=ROBOT,
            left_robot_combination=ROBOT, right_robot_combination=ROBOT,
            compensate_coriolis_centrifugal=self.env.compensate_coriolis_centrifugal,
            record_cameras=self.record_cameras, obs_mode="rgb" if self.record_cameras else "state",
            traj_index=0, elapsed_steps=self.total_steps, success_final=success,
            left_action_dim=8, right_action_dim=8, normalize_action=self.env.agent.left.uses_normalized_actions,
            args=self._args, privileged_schema=summarize_privileged_schema(self._privileged))
        doc.update(source_type=self.mode, source_desc="CoDL Cross-EEF")
        if self.record_cameras:
            doc["env_info"]["camera"]["wrist_mounts"] = self._mounts
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = path.with_suffix(".metadata.json")
        timeline_path = path.with_suffix(".timeline.json")
        with TemporaryDirectory(dir=path.parent, prefix=".trajectory-") as staging:
            directory = Path(staging)
            self._writer.write_trajectory_hdf5(
                directory / "trajectory", traj_index=0, obs_list=self._obs, action_list=self._actions,
                terminated_list=self._terminated, truncated_list=self._truncated, reward_list=self._rewards,
                success_list=self._success, privileged_list=self._privileged, args=self._args,
                control_freq=self.env.control_freq, action_dim=16)
            self._writer.write_metadata_json(directory / "metadata", doc)
            self._writer.write_metadata_json(directory / "timeline", timeline)
            # The HDF5 is the publication marker. All files are on the destination filesystem.
            _publish(directory, metadata, timeline_path, path)
        self._summary = dict(task=self.task, seed=self.seed, success=success, total_steps=self.total_steps,
                             record_cameras=self.record_cameras, hdf5_path=str(path),
                             metadata_path=str(metadata), timeline_path=str(timeline_path))
        return dict(self._summary)

    def discard(self) -> None:
        """Release resources without publishing an episode (e.g. failed initialization)."""
        self._closed = True
        self._resources.close()
        self._obs.clear()
        self._privileged.clear()
        self._rgb.clear()
        self._cameras.clear()

    def close(self) -> dict:
        summary = self.save()
        self.discard()
        return summary
