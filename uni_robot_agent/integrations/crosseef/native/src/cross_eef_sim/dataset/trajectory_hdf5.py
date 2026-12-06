"""
ManiSkill style trajectory HDF5 + sidecar JSON for cross_eef_sim teleop.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

from cross_eef_sim.dataset.privileged_info import (
    assert_privileged_list_aligned,
    empty_privileged_dict,
    write_privileged_hdf5_group,
)

SCHEMA_VERSION = "cross_eef_sim/trajectory/v1"
OBS_ALIGNMENT = "pre_step"


def _assert_episode_lists_aligned(
    *,
    obs_list: list[Any],
    action_list: list[np.ndarray],
    terminated_list: list[bool],
    truncated_list: list[bool],
    reward_list: list[float],
    success_list: list[bool],
    action_dim: int,
) -> None:
    """Ensure one row per control step across HDF5 datasets."""
    n = len(action_list)
    pairs = [
        ("obs_list", len(obs_list)),
        ("terminated_list", len(terminated_list)),
        ("truncated_list", len(truncated_list)),
        ("reward_list", len(reward_list)),
        ("success_list", len(success_list)),
    ]
    bad = {name: ln for name, ln in pairs if ln != n}
    if bad:
        raise ValueError(
            "Per-step lists must all have the same length as action_list "
            f"({n}); mismatches: {bad}"
        )
    adim = int(action_dim)
    for i, a in enumerate(action_list):
        flat = np.asarray(a, dtype=np.float32).reshape(-1)
        if flat.shape[0] != adim:
            raise ValueError(
                f"action_list[{i}] has length {flat.shape[0]}, expected action_dim={adim}"
            )


def metadata_json_path(h5_path: Path) -> Path:
    return h5_path.with_name(h5_path.stem + ".metadata.json")


def intrinsic_cv_from_fovy_vertical(
    width: int, height: int, fovy_rad: float
) -> np.ndarray:
    """OpenCV-style K matrix; vertical FOV (matches SAPIEN ``fovy`` on pinhole camera)."""
    fy = (height / 2.0) / float(np.tan(fovy_rad / 2.0))
    fx = fy * (width / float(height))
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _world_pose_matrix_from_look_at(
    cam_pos: np.ndarray, look_at: np.ndarray
) -> np.ndarray:
    """4x4 world pose (SAPIEN robotics camera: columns forward, left, up)."""
    cam_pos = np.asarray(cam_pos, dtype=np.float32).reshape(3)
    look_at = np.asarray(look_at, dtype=np.float32).reshape(3)
    forward = look_at - cam_pos
    forward = forward / max(np.linalg.norm(forward), 1e-6)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right = right / max(np.linalg.norm(right), 1e-6)
    up = np.cross(right, forward)
    up = up / max(np.linalg.norm(up), 1e-6)
    left = np.cross(up, forward)
    rot = np.column_stack([forward, left, up])
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = rot
    mat[:3, 3] = cam_pos
    return mat


def build_metadata_document(
    *,
    task: str,
    seed: int,
    control_freq: float,
    controller: str,
    horizon: int,
    robot_combination: str | None,
    left_robot_combination: str | None = None,
    right_robot_combination: str | None = None,
    compensate_coriolis_centrifugal: bool,
    record_cameras: bool,
    obs_mode: str,
    traj_index: int,
    elapsed_steps: int,
    success_final: bool,
    left_action_dim: int,
    right_action_dim: int,
    normalize_action: bool = False,
    args: Any | None = None,
    privileged_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    left_uid = left_robot_combination or robot_combination
    right_uid = right_robot_combination or robot_combination
    robot_uid = (
        str(robot_combination)
        if robot_combination is not None
        else f"{left_uid}__{right_uid}"
    )
    env_kwargs: dict[str, Any] = {
        "seed": int(seed),
        "robot_combination": None if robot_combination is None else str(robot_combination),
        "controller_type": str(controller),
        "control_freq": float(control_freq),
        "compensate_coriolis_centrifugal": bool(compensate_coriolis_centrifugal),
    }
    if left_robot_combination is not None:
        env_kwargs["left_robot_combination"] = str(left_robot_combination)
    if right_robot_combination is not None:
        env_kwargs["right_robot_combination"] = str(right_robot_combination)
    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "env_info": {
            "env_id": str(task),
            "max_episode_steps": int(horizon),
            "obs_mode": str(obs_mode),
            "obs_alignment": OBS_ALIGNMENT,
            "sim_backend": "sapien_physx",
            "robot_uids": [
                f"{left_uid}_left",
                f"{right_uid}_right",
            ],
            "robot_combination": robot_uid,
            "left_robot_combination": None if left_robot_combination is None else str(left_robot_combination),
            "right_robot_combination": None if right_robot_combination is None else str(right_robot_combination),
            "action_layout": "concat[left_arm, right_arm]",
            "left_action_dim": int(left_action_dim),
            "right_action_dim": int(right_action_dim),
            "normalize_action": bool(normalize_action),
            "env_kwargs": env_kwargs,
        },
        "episodes": [
            {
                "episode_id": int(traj_index),
                "group": f"traj_{traj_index}",
                "reset_kwargs": {"seed": int(seed)},
                "control_mode": "pd_joint_pos"
                if controller == "pd"
                else "kinematic_joint",
                "elapsed_steps": int(elapsed_steps),
                "success": bool(success_final),
            }
        ],
        "source_type": "human",
        "source_desc": "quest_teleop_collect",
    }
    if privileged_schema:
        doc["env_info"]["privileged_info"] = privileged_schema
    if record_cameras and args is not None:
        doc["env_info"]["camera"] = {
            "width": int(args.camera_width),
            "height": int(args.camera_height),
            "fovy_deg": float(args.camera_fovy_deg),
            "near": float(args.camera_near),
            "far": float(args.camera_far),
            "hand_camera_link": str(args.hand_camera_link),
            "global_cam_pos": [float(x) for x in args.global_cam_pos],
            "global_look_at": [float(x) for x in args.global_look_at],
            "hand_cam_offset_xyz": [float(x) for x in args.hand_cam_offset_xyz],
        }
        if getattr(args, "hand_cam_quat_wxyz", None) is not None:
            doc["env_info"]["camera"]["hand_cam_quat_wxyz"] = [
                float(x) for x in args.hand_cam_quat_wxyz
            ]
    return doc


def write_metadata_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".~writing")
    try:
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(doc, fp, indent=2, ensure_ascii=False)
            fp.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def write_trajectory_hdf5(
    out_path: Path,
    *,
    traj_index: int,
    obs_list: list[dict[str, Any]],
    action_list: list[np.ndarray],
    terminated_list: list[bool],
    truncated_list: list[bool],
    reward_list: list[float],
    success_list: list[bool],
    args: Any,
    control_freq: float,
    action_dim: int,
    privileged_list: list[dict[str, Any]] | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> None:
    """Write one trajectory group under ``traj_{index}``.

    If ``out_path`` already exists, existing ``traj_*`` / ``episode_*`` groups
    are preserved and the new group is appended (copy to a temp file, modify,
    then ``os.replace``) so multi-episode pipelines (e.g. data augmentation) do
    not overwrite prior trajectories.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tname = f"traj_{int(traj_index)}"
    success_final = bool(success_list[-1]) if success_list else False
    adim = int(action_dim)

    _assert_episode_lists_aligned(
        obs_list=obs_list,
        action_list=action_list,
        terminated_list=terminated_list,
        truncated_list=truncated_list,
        reward_list=reward_list,
        success_list=success_list,
        action_dim=adim,
    )
    n_ep = len(action_list)
    if privileged_list is None:
        privileged_list = [empty_privileged_dict() for _ in range(n_ep)]
    assert_privileged_list_aligned(privileged_list, expected_len=n_ep)

    has_rgb = bool(obs_list and "rgb_global" in obs_list[0])
    if has_rgb and not getattr(args, "record_cameras", False):
        raise ValueError(
            "obs_list contains RGB keys but args.record_cameras is False; inconsistent collect state."
        )

    tmp = out_path.with_name(out_path.name + ".~writing")

    def _populate_group(h5: h5py.File) -> None:
        if tname in h5:
            del h5[tname]
        grp = h5.create_group(tname)
        grp.attrs["success"] = success_final
        grp.attrs["control_freq"] = float(control_freq)

        if action_list:
            actions = np.asarray(action_list, dtype=np.float32)
        else:
            actions = np.zeros((0, adim), dtype=np.float32)
        grp.create_dataset("actions", data=actions, dtype=np.float32)

        def _bool_ds(name: str, values: list[bool]) -> None:
            arr = np.asarray(values, dtype=np.bool_)
            grp.create_dataset(name, data=arr)

        _bool_ds("terminated", terminated_list)
        _bool_ds("truncated", truncated_list)
        _bool_ds("success", success_list)

        rewards = (
            np.asarray(reward_list, dtype=np.float32)
            if reward_list
            else np.zeros((0,), dtype=np.float32)
        )
        grp.create_dataset("rewards", data=rewards, dtype=np.float32)

        obs_root = grp.create_group("obs")
        agent = obs_root.create_group("agent")
        if obs_list:
            agent.create_dataset(
                "left_qpos",
                data=np.stack([o["left_qpos"] for o in obs_list], axis=0),
                dtype=np.float32,
            )
            agent.create_dataset(
                "right_qpos",
                data=np.stack([o["right_qpos"] for o in obs_list], axis=0),
                dtype=np.float32,
            )
            agent.create_dataset(
                "left_qvel",
                data=np.stack([o["left_qvel"] for o in obs_list], axis=0),
                dtype=np.float32,
            )
            agent.create_dataset(
                "right_qvel",
                data=np.stack([o["right_qvel"] for o in obs_list], axis=0),
                dtype=np.float32,
            )

        if has_rgb:
            sd = obs_root.create_group("sensor_data")
            rgb_compression = str(
                getattr(args, "hdf5_rgb_compression", "lzf") or "none"
            ).lower()
            if rgb_compression == "none":
                comp_kw = {}
            elif rgb_compression == "lzf":
                comp_kw = {"compression": "lzf"}
            elif rgb_compression == "gzip":
                level = int(getattr(args, "hdf5_rgb_gzip_level", 1))
                comp_kw = {"compression": "gzip", "compression_opts": level}
            else:
                raise ValueError(
                    "Unsupported HDF5 RGB compression "
                    f"{rgb_compression!r}; use 'none', 'lzf', or 'gzip'."
                )

            def _write_rgb(group: h5py.Group, key: str, label: str) -> None:
                first = np.asarray(obs_list[0][key], dtype=np.uint8)
                n = len(obs_list)
                chunk_n = min(
                    int(getattr(args, "hdf5_rgb_chunk_frames", 64)),
                    max(1, n),
                )
                if progress_callback is not None:
                    progress_callback(
                        f"writing {label} RGB: {n} frames, compression={rgb_compression}, chunk={chunk_n}"
                    )
                ds = group.create_dataset(
                    "rgb",
                    shape=(n,) + first.shape,
                    dtype=np.uint8,
                    chunks=(chunk_n,) + first.shape,
                    **comp_kw,
                )
                for start in range(0, n, chunk_n):
                    end = min(start + chunk_n, n)
                    ds[start:end] = np.stack(
                        [
                            np.asarray(o[key], dtype=np.uint8)
                            for o in obs_list[start:end]
                        ],
                        axis=0,
                    )
                    if progress_callback is not None and (
                        end == n or end % max(chunk_n * 10, 1) == 0
                    ):
                        progress_callback(f"  {label}: {end}/{n} frames")

            bc = sd.create_group("base_camera")
            _write_rgb(bc, "rgb_global", "base_camera")
            lw = sd.create_group("left_wrist_camera")
            _write_rgb(lw, "rgb_left_wrist", "left_wrist_camera")
            rw = sd.create_group("right_wrist_camera")
            _write_rgb(rw, "rgb_right_wrist", "right_wrist_camera")

            sp = obs_root.create_group("sensor_param")
            w, h = int(args.camera_width), int(args.camera_height)
            fovy = float(np.deg2rad(float(args.camera_fovy_deg)))
            K = intrinsic_cv_from_fovy_vertical(w, h, fovy)
            for cam_name in ("base_camera", "left_wrist_camera", "right_wrist_camera"):
                g = sp.create_group(cam_name)
                g.create_dataset("intrinsic_cv", data=K, dtype=np.float32)
            world_t = _world_pose_matrix_from_look_at(
                np.asarray(args.global_cam_pos, dtype=np.float32),
                np.asarray(args.global_look_at, dtype=np.float32),
            )
            sp["base_camera"].create_dataset(
                "world_T_camera_sapien", data=world_t, dtype=np.float32
            )

        write_privileged_hdf5_group(grp, privileged_list)

    try:
        if out_path.exists():
            shutil.copy2(out_path, tmp)
            with h5py.File(tmp, "a") as h5:
                _populate_group(h5)
        else:
            with h5py.File(tmp, "w") as h5:
                h5.attrs["schema_version"] = SCHEMA_VERSION
                h5.attrs["obs_alignment"] = OBS_ALIGNMENT
                _populate_group(h5)

        os.replace(tmp, out_path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def resolve_trajectory_group(f: h5py.File, episode_index: int) -> h5py.Group:
    """Prefer ``traj_{i}``, fall back to legacy ``episode_{i}``."""
    k = f"traj_{episode_index}"
    if k in f:
        return f[k]
    legacy = f"episode_{episode_index}"
    if legacy in f:
        return f[legacy]
    avail = sorted(
        x for x in f.keys() if x.startswith("traj_") or x.startswith("episode_")
    )
    raise KeyError(
        f"No traj_{episode_index} or episode_{episode_index}. Available: {avail}"
    )


def load_actions_array(grp: h5py.Group) -> np.ndarray:
    """Load actions from new or legacy layout."""
    return np.array(grp["actions"], dtype=np.float32)
