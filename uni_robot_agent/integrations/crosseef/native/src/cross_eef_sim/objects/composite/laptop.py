"""Laptop object - PartNet-Mobility 11581 with hinged screen.

Loads from URDF. Screen: revolute joint, qpos ~0.6 open, qpos ~-1.5 closed.
"""

from __future__ import annotations

import numpy as np
import sapien

from cross_eef_sim.objects.primitives import SapienObjectBase
from cross_eef_sim.utils.assets import get_object_path


def _load_laptop_urdf(
    scene: sapien.Scene,
    name: str,
    scale: float = 0.35,
) -> sapien.Articulation:
    """Load PartNet-Mobility laptop (11581) from URDF. scale=0.35 for ~0.4m size."""
    urdf_path = get_object_path("partnet_mobility/11581/mobility.urdf")
    if not urdf_path.exists():
        raise FileNotFoundError(f"Laptop URDF not found: {urdf_path}")

    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    loader.scale = scale
    art = loader.load(str(urdf_path))
    if art is None:
        raise RuntimeError(f"Failed to load laptop from {urdf_path}")
    art.set_name(name)
    return art


class LaptopObject(SapienObjectBase):
    """
    Laptop with hinged screen. PartNet-Mobility 11581.

    - link_1: base (keyboard)
    - link_0: screen (revolute, qpos ~0.6 open, qpos ~-1.5 closed)
    - Success: screen closed (qpos < -0.5) and mouse on keyboard surface
    """

    def __init__(
        self,
        scene: sapien.Scene,
        name: str = "laptop",
        scale: float = 0.35,
        pose: sapien.Pose | None = None,
    ):
        self._scale = scale
        # Keyboard surface bounds (approx, in link_1 frame)
        self._SURFACE_HALF_X = 0.4 * scale
        self._SURFACE_HALF_Y = 0.25 * scale
        self._SURFACE_Z = 0.15 * scale  # top of keyboard above root
        art = _load_laptop_urdf(scene, name, scale=scale)
        if pose is not None:
            art.set_root_pose(pose)
        super().__init__(art, name)
        self._articulation = art
        self.root_body = name

    @property
    def actor(self):
        return self._articulation

    def get_pose(self) -> sapien.Pose:
        return self._articulation.get_pose()

    def set_pose(self, pose: sapien.Pose) -> None:
        self._articulation.set_root_pose(pose)

    def get_screen_qpos(self) -> float:
        """Screen joint position. ~0.6 open, ~-1.5 closed."""
        qpos = self._articulation.get_qpos()
        return float(qpos[0]) if qpos is not None and len(qpos) > 0 else 0.0

    def set_screen_qpos(self, q: float) -> None:
        qpos = self._articulation.get_qpos()
        if qpos is not None and len(qpos) > 0:
            qpos = np.array(qpos)
            qpos[0] = q
            self._articulation.set_qpos(qpos)

    def _get_base_link_pose(self) -> sapien.Pose:
        """World pose of base (link_1) for surface check."""
        links = self._articulation.get_links()
        for link in links:
            if link.get_name() == "link_1":
                return link.get_entity_pose()
        return self.get_pose()

    def is_screen_closed(self, threshold: float = -1.0) -> bool:
        """Screen closed when qpos < threshold."""
        return self.get_screen_qpos() < threshold

    def point_on_keyboard_surface(
        self, point_world: np.ndarray, z_tol: float = 0.03
    ) -> bool:
        """Check if point is on keyboard surface (xy within bounds, z above surface)."""
        base_pose = self._get_base_link_pose()
        p = np.array(point_world)
        R = base_pose.to_transformation_matrix()[:3, :3]
        t = base_pose.p
        local = R.T @ (p - t)
        in_xy = (
            -self._SURFACE_HALF_X < local[0] < self._SURFACE_HALF_X
            and -self._SURFACE_HALF_Y < local[1] < self._SURFACE_HALF_Y
        )
        # Mouse on top surface: z above keyboard surface
        surface_z = self._SURFACE_Z
        in_z = local[2] > surface_z - z_tol
        return in_xy and in_z
