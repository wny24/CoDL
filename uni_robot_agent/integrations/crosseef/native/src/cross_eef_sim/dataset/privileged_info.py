"""Schemas and helpers for privileged (oracle) object state in trajectory HDF5."""

from __future__ import annotations

from typing import Any

import numpy as np


def pack_rigid_object(obj: Any) -> tuple[np.ndarray, np.ndarray]:
    """World-frame pose from any object exposing ``get_pose()`` → SAPIEN Pose."""

    pose = obj.get_pose()
    p = np.asarray(pose.p, dtype=np.float32).reshape(3)
    q = np.asarray(pose.q, dtype=np.float32).reshape(4)
    return p, q


def empty_privileged_dict() -> dict[str, Any]:
    """Default structure for one timestep."""
    return {"objects": {}, "extras": {}}


def pack_extra_scalar(value: float | np.floating) -> np.ndarray:
    """One float32 value per step; stacked to shape ``[T]`` in HDF5."""

    return np.array(float(value), dtype=np.float32)


def summarize_privileged_schema(
    privileged_list: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Produce metadata describing the first timestep's keys (all timesteps must match)."""
    if not privileged_list:
        return None
    p0 = privileged_list[0]
    objs = p0.get("objects") or {}
    ext = p0.get("extras") or {}
    if not objs and not ext:
        return None
    out: dict[str, Any] = {
        "object_keys": sorted(objs.keys()),
        "extras_keys": sorted(ext.keys()),
        "pose_quat_convention": "wxyz",
        "pose_frame": "world",
    }
    shapes: dict[str, list[int]] = {}
    for k, v in ext.items():
        arr = np.asarray(v, dtype=np.float32).reshape(-1)
        shapes[k] = [int(arr.size)]
    if shapes:
        out["extras_shapes"] = shapes
    return out


def assert_privileged_list_aligned(
    privileged_list: list[dict[str, Any]],
    *,
    expected_len: int,
) -> None:
    if len(privileged_list) != expected_len:
        raise ValueError(
            f"privileged_list length {len(privileged_list)} != expected {expected_len}"
        )
    if not privileged_list:
        return
    obj0 = set((privileged_list[0].get("objects") or {}).keys())
    ext0 = set((privileged_list[0].get("extras") or {}).keys())
    for t, pl in enumerate(privileged_list):
        okt = set((pl.get("objects") or {}).keys())
        ekt = set((pl.get("extras") or {}).keys())
        if okt != obj0 or ekt != ext0:
            raise ValueError(
                f"privileged_info key mismatch at t={t}: objects {okt} vs {obj0}, extras {ekt} vs {ext0}"
            )


def stack_privileged_for_hdf5(
    privileged_list: list[dict[str, Any]],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    """Stack [T,3] / [T,4] for objects; extras as [T] or [T,k] float32."""
    obj_keys = sorted((privileged_list[0].get("objects") or {}).keys())
    ext_keys = sorted((privileged_list[0].get("extras") or {}).keys())
    objects_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in obj_keys:
        pos = np.stack([pl["objects"][name][0] for pl in privileged_list], axis=0)
        quat = np.stack([pl["objects"][name][1] for pl in privileged_list], axis=0)
        objects_out[name] = (pos.astype(np.float32), quat.astype(np.float32))
    extras_out: dict[str, np.ndarray] = {}
    for name in ext_keys:
        rows = [
            np.asarray(pl["extras"][name], dtype=np.float32).reshape(-1)
            for pl in privileged_list
        ]
        widths = {r.size for r in rows}
        if len(widths) != 1:
            raise ValueError(f"extras[{name}] inconsistent widths: {widths}")
        w = rows[0].size
        stacked = np.stack(rows, axis=0)
        if w == 1:
            extras_out[name] = stacked.reshape(-1)
        else:
            extras_out[name] = stacked
    return objects_out, extras_out


def write_privileged_hdf5_group(
    grp: Any, privileged_list: list[dict[str, Any]]
) -> None:
    """Create ``privileged_info`` under trajectory group ``grp``."""
    if not privileged_list:
        return
    p0 = privileged_list[0]
    if not (p0.get("objects") or {}) and not (p0.get("extras") or {}):
        return
    root = grp.create_group("privileged_info")
    objs, extras = stack_privileged_for_hdf5(privileged_list)
    og = root.create_group("objects")
    for name, (pos, quat) in objs.items():
        g = og.create_group(str(name))
        g.create_dataset("pos", data=pos, dtype=np.float32)
        g.create_dataset("quat", data=quat, dtype=np.float32)
    if extras:
        eg = root.create_group("extras")
        for name, arr in extras.items():
            eg.create_dataset(str(name), data=arr, dtype=np.float32)
