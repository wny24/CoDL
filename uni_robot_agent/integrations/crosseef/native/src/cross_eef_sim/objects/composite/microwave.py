"""Microwave object - PartNet-Mobility 7320 with hinged door.

Loads from URDF. Door: revolute joint 0 (closed) to π/2 (open).
Success: object in microwave cavity AND door closed (qpos < 0.1).
"""

from __future__ import annotations

import numpy as np
import sapien

from cross_eef_sim.objects.primitives import SapienObjectBase
from cross_eef_sim.utils.assets import get_object_path


def _load_microwave_urdf(
    scene: sapien.Scene,
    name: str,
    scale: float = 0.5,
) -> sapien.Articulation:
    """Load PartNet-Mobility microwave (7320) from URDF. scale=0.5 for ~0.5m size."""
    urdf_path = get_object_path("partnet_mobility/7320/mobility.urdf")
    if not urdf_path.exists():
        raise FileNotFoundError(f"Microwave URDF not found: {urdf_path}")

    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    loader.scale = scale
    art = loader.load(str(urdf_path))
    if art is None:
        raise RuntimeError(f"Failed to load microwave from {urdf_path}")
    art.set_name(name)
    return art


class MicrowaveObject(SapienObjectBase):
    """
    Microwave with hinged door. PartNet-Mobility 7320.

    - Base: fixed root
    - link_1: frame (fixed to base, Y-up→Z-up)
    - link_0: door (revolute 0 to π/2, 0=closed)
    - Success: object in cavity AND door closed (qpos < 0.1)
    """

    def __init__(
        self,
        scene: sapien.Scene,
        name: str = "microwave",
        scale: float = 0.5,
        pose: sapien.Pose | None = None,
    ):
        """scale: URDF mesh scale. 0.5 gives ~0.5m microwave (PartNet 7320 bbox ~1.6m)."""
        self._scale = scale
        # Cavity bounds scale with model (frame link frame)
        self._CAVITY_X = 0.25 * scale
        self._CAVITY_Y = 0.15 * scale
        self._CAVITY_Z = 0.15 * scale
        art = _load_microwave_urdf(scene, name, scale=scale)
        if pose is not None:
            art.set_root_pose(pose)
        super().__init__(art, name)
        self._articulation = art
        self.root_body = name
        self.body_size = np.array([0.5, 0.45, 0.35]) * scale
        # bbox min_z ≈ -0.43 * scale (PartNet 7320 Y-up, after Z-up rotation)
        self.bottom_offset = np.array([0, 0, -0.43 * scale])
        self.top_offset = np.array([0, 0, 0.43 * scale])
        self.horizontal_radius = 0.25 * scale

    @property
    def actor(self):
        return self._articulation

    def get_pose(self) -> sapien.Pose:
        return self._articulation.get_pose()

    def set_pose(self, pose: sapien.Pose) -> None:
        self._articulation.set_root_pose(pose)

    def get_door_qpos(self) -> float:
        """Door joint position. 0 = closed, π/2 = open."""
        qpos = self._articulation.get_qpos()
        return float(qpos[0]) if qpos is not None and len(qpos) > 0 else 0.0

    def get_frame_link_pose(self) -> sapien.Pose:
        """World pose of frame link (link_1) for cavity check."""
        links = self._articulation.get_links()
        for link in links:
            if link.get_name() == "link_1":
                return link.get_entity_pose()
        return self.get_pose()

    def is_door_closed(self, threshold: float = 0.1) -> bool:
        return self.get_door_qpos() < threshold

    def point_in_cavity(self, point_world: np.ndarray) -> bool:
        """Check if point is inside microwave cavity (in frame link frame)."""
        frame_pose = self.get_frame_link_pose()
        p = np.array(point_world)
        R = frame_pose.to_transformation_matrix()[:3, :3]
        t = frame_pose.p
        local = R.T @ (p - t)
        return (
            -self._CAVITY_X < local[0] < self._CAVITY_X
            and -self._CAVITY_Y < local[1] < self._CAVITY_Y
            and -self._CAVITY_Z < local[2] < self._CAVITY_Z
        )
