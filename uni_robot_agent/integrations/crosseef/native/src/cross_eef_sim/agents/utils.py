"""
Agent utilities: joint lookup, action-space flattening.

Adapted from ManiSkill mani_skill/agents/utils.py for plain SAPIEN (no torch).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from pathlib import Path
from typing import Sequence

import numpy as np
import sapien
from gymnasium import spaces


def urdf_breadth_first_joint_names(
    urdf_path: str | Path,
    exclude_joint_names: Sequence[str] = (),
) -> tuple[str, ...]:
    """Return controlled URDF joints in SAPIEN articulation order.

    SAPIEN enumerates articulation joints breadth-first through the link tree,
    while the Stage-I differentiable URDF model retains XML declaration order.
    The two orders differ for branched dexterous hands.  ``exclude_joint_names``
    mirrors the controller's removal of mimic joints.
    """

    root = ET.parse(Path(urdf_path)).getroot()
    link_names = [link.attrib["name"] for link in root.findall("link")]
    children_by_parent: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    child_links: set[str] = set()
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is None or child is None:
            raise ValueError(f"{urdf_path}: joint is missing parent/child")
        parent_name = parent.attrib["link"]
        child_name = child.attrib["link"]
        children_by_parent[parent_name].append(
            (joint.attrib["name"], joint.attrib.get("type", "fixed"), child_name)
        )
        child_links.add(child_name)

    roots = [name for name in link_names if name not in child_links]
    if not roots:
        raise ValueError(f"{urdf_path}: cannot find a root link")
    excluded = set(exclude_joint_names)
    queue = deque(roots)
    visited: set[str] = set()
    joint_names: list[str] = []
    while queue:
        link_name = queue.popleft()
        if link_name in visited:
            continue
        visited.add(link_name)
        for joint_name, joint_type, child_name in children_by_parent[link_name]:
            if joint_type not in {"fixed", "floating"} and joint_name not in excluded:
                joint_names.append(joint_name)
            queue.append(child_name)
    return tuple(joint_names)


def get_active_joint_indices(
    articulation: sapien.Articulation,
    joint_names: Sequence[str],
) -> np.ndarray:
    """Get indices of joint names in the articulation's active joints list."""
    all_joint_names = [j.name for j in articulation.get_active_joints()]
    missing = [n for n in joint_names if n not in all_joint_names]
    if missing:
        raise ValueError(
            f"Joint names not in active joints: {missing}. Active: {all_joint_names}"
        )
    return np.array([all_joint_names.index(n) for n in joint_names], dtype=np.int32)


def get_joints_by_names(
    articulation: sapien.Articulation,
    joint_names: Sequence[str],
) -> list:
    """Get Joint objects by name from the articulation's active joints."""
    joints = articulation.get_active_joints()
    indices = get_active_joint_indices(articulation, joint_names)
    return [joints[i] for i in indices]


def flatten_action_spaces(
    action_spaces: dict[str, spaces.Space],
) -> tuple[spaces.Box, dict[str, tuple[int, int]]]:
    """
    Flatten multiple Box action spaces into a single Box space.

    Returns:
        (flat_action_space, action_mapping) where action_mapping maps uid -> (start, end).
    """
    action_dims: list[int] = []
    low_list: list[np.ndarray] = []
    high_list: list[np.ndarray] = []
    action_mapping: dict[str, tuple[int, int]] = {}
    offset = 0

    for action_name, action_space in action_spaces.items():
        if isinstance(action_space, spaces.Box):
            assert len(action_space.shape) == 1, (action_name, action_space)
        else:
            raise TypeError(f"Expected Box, got {type(action_space)}")

        dim = int(action_space.shape[0])
        action_dims.append(dim)
        low_list.append(np.asarray(action_space.low))
        high_list.append(np.asarray(action_space.high))
        action_mapping[action_name] = (offset, offset + dim)
        offset += dim

    flat_space = spaces.Box(
        low=np.hstack(low_list),
        high=np.hstack(high_list),
        shape=(sum(action_dims),),
        dtype=np.float32,
    )
    return flat_space, action_mapping


def normalize_action_space(action_space: spaces.Box) -> spaces.Box:
    """Map a physical Box to normalized [-1, 1] per dimension (ManiSkill-style)."""
    if not isinstance(action_space, spaces.Box):
        raise TypeError(type(action_space))
    if len(action_space.shape) != 1:
        raise NotImplementedError("Only 1-D Box action spaces are supported")
    return spaces.Box(
        low=-1.0,
        high=1.0,
        shape=action_space.shape,
        dtype=np.float32,
    )


def clip_and_scale_action_to_physical(
    action: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
) -> np.ndarray:
    """
    Clip policy actions to [-1, 1] then scale to [low, high] per dimension.

    For dimensions where high - low is ~0, the output is the midpoint.
    """
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
    lo = np.asarray(low, dtype=np.float64).reshape(-1)
    hi = np.asarray(high, dtype=np.float64).reshape(-1)
    if a.shape != lo.shape or a.shape != hi.shape:
        raise ValueError(
            f"action shape {a.shape} does not match bounds shape {lo.shape}"
        )
    span = hi - lo
    mid = 0.5 * (hi + lo)
    use_linear = np.isfinite(span) & (np.abs(span) > 1e-8)
    out = np.where(use_linear, mid + 0.5 * span * a, mid)
    return out.astype(np.float32)


def physical_action_to_normalized(
    action: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
) -> np.ndarray:
    """
    Map physical commands in [low, high] to [-1, 1] (inverse of ``clip_and_scale_action_to_physical``).
    Degenerate spans map to 0 in [-1, 1].
    """
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    lo = np.asarray(low, dtype=np.float64).reshape(-1)
    hi = np.asarray(high, dtype=np.float64).reshape(-1)
    if a.shape != lo.shape or a.shape != hi.shape:
        raise ValueError(
            f"action shape {a.shape} does not match bounds shape {lo.shape}"
        )
    span = hi - lo
    mid = 0.5 * (hi + lo)
    use_linear = np.isfinite(span) & (np.abs(span) > 1e-8)
    normalized = np.where(use_linear, (a - mid) / (0.5 * span), 0.0)
    return np.clip(normalized, -1.0, 1.0).astype(np.float32)
