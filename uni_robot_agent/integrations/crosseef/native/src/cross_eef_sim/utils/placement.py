"""Placement samplers for object initialization."""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from transforms3d.quaternions import axangle2quat

if TYPE_CHECKING:
    pass


@runtime_checkable
class SapienObject(Protocol):
    """Protocol for objects that can be placed."""

    name: str

    def get_pose(self) -> Any: ...
    def set_pose(self, pose: Any) -> None: ...


class UniformRandomSampler:
    """Sample object pose uniformly within ranges."""

    def __init__(
        self,
        name: str,
        obj: SapienObject,
        x_range: tuple[float, float] | list[float],
        y_range: tuple[float, float] | list[float],
        rotation: tuple[float, float] = (0.0, 0.0),
        rotation_axis: str = "z",
        reference_pos: np.ndarray | None = None,
        z_offset: float = 0.0,
    ):
        self.name = name
        self.obj = obj
        self.x_range = x_range
        self.y_range = y_range
        self.rotation = rotation
        self.rotation_axis = rotation_axis
        self.reference_pos = reference_pos if reference_pos is not None else np.zeros(3)
        self.z_offset = z_offset

    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        """Sample (position, quat_wxyz)."""
        x = np.random.uniform(*self.x_range)
        y = np.random.uniform(*self.y_range)
        z_rot = np.random.uniform(*self.rotation)
        pos = self.reference_pos + np.array([x, y, self.z_offset])
        quat = axangle2quat([0, 0, 1], z_rot)
        return pos, quat


class SequentialCompositeSampler:
    """Composite sampler that runs multiple samplers in sequence."""

    def __init__(self, name: str = "ObjectSampler"):
        self.name = name
        self.samplers: list[tuple[str, UniformRandomSampler]] = []

    def append_sampler(
        self,
        sampler: UniformRandomSampler,
    ) -> None:
        """Add a sampler."""
        self.samplers.append((sampler.name, sampler))

    def sample(self) -> dict[str, tuple[np.ndarray, np.ndarray, SapienObject]]:
        """Sample all objects. Returns {name: (pos, quat, obj)}."""
        result = {}
        for _, s in self.samplers:
            pos, quat = s.sample()
            result[s.name] = (pos, quat, s.obj)
        return result
