"""Drawer object - cabinet with sliding drawer."""

from __future__ import annotations

import numpy as np
import sapien

from cross_eef_sim.objects.primitives import SapienObjectBase
from transforms3d.quaternions import axangle2quat
from cross_eef_sim.utils.assets import create_material_with_texture, is_render_disabled


# Cabinet geometry from BiXEmbodiment cabinet.xml (MuJoCo half-sizes)
_WOOD_RGBA = (0.588, 0.157, 0.106, 1.0)


def _create_drawer_articulation(
    scene: sapien.Scene,
    name: str,
    friction: tuple[float, float, float],
    density: float,
    use_texture: bool,
    texture_name: str,
) -> sapien.Articulation:
    """Build cabinet articulation: base (root) + drawer (prismatic child)."""
    pm = scene.create_physical_material(
        static_friction=friction[0],
        dynamic_friction=friction[1],
        restitution=friction[2],
    )
    vis_mat, _ = (
        create_material_with_texture(texture_name) if use_texture else (None, False)
    )
    if vis_mat is None and not is_render_disabled():
        from sapien.render import RenderMaterial

        vis_mat = RenderMaterial()
        vis_mat.base_color = list(_WOOD_RGBA)

    builder = scene.create_articulation_builder()

    # ---- Root link: cabinet base (fixed frame) ----
    base = builder.create_link_builder()
    base.set_name("base")

    # Base geoms from cabinet.xml (positions in base frame)
    # Left wall: pos -0.192 0 0.112, size 0.008 0.144 0.112
    base.add_box_collision(
        pose=sapien.Pose([-0.192, 0, 0.112], [1, 0, 0, 0]),
        half_size=np.array([0.008, 0.144, 0.112]),
        material=pm,
        density=density,
    )
    base.add_box_visual(
        pose=sapien.Pose([-0.192, 0, 0.112], [1, 0, 0, 0]),
        half_size=np.array([0.008, 0.144, 0.112]),
        material=vis_mat,
    )
    # Right wall
    base.add_box_collision(
        pose=sapien.Pose([0.192, 0, 0.112], [1, 0, 0, 0]),
        half_size=np.array([0.008, 0.144, 0.112]),
        material=pm,
        density=density,
    )
    base.add_box_visual(
        pose=sapien.Pose([0.192, 0, 0.112], [1, 0, 0, 0]),
        half_size=np.array([0.008, 0.144, 0.112]),
        material=vis_mat,
    )
    # Top (horizontal)
    base.add_box_collision(
        pose=sapien.Pose([0, 0.136, 0.104], [1, 0, 0, 0]),
        half_size=np.array([0.184, 0.008, 0.104]),
        material=pm,
        density=density,
    )
    base.add_box_visual(
        pose=sapien.Pose([0, 0.136, 0.104], [1, 0, 0, 0]),
        half_size=np.array([0.184, 0.008, 0.104]),
        material=vis_mat,
    )
    # Bottom
    base.add_box_collision(
        pose=sapien.Pose([0, 0, 0.016], [1, 0, 0, 0]),
        half_size=np.array([0.184, 0.144, 0.008]),
        material=pm,
        density=density,
    )
    base.add_box_visual(
        pose=sapien.Pose([0, 0, 0.016], [1, 0, 0, 0]),
        half_size=np.array([0.184, 0.144, 0.008]),
        material=vis_mat,
    )
    # Top plate
    base.add_box_collision(
        pose=sapien.Pose([0, 0, 0.216], [1, 0, 0, 0]),
        half_size=np.array([0.184, 0.144, 0.008]),
        material=pm,
        density=density,
    )
    base.add_box_visual(
        pose=sapien.Pose([0, 0, 0.216], [1, 0, 0, 0]),
        half_size=np.array([0.184, 0.144, 0.008]),
        material=vis_mat,
    )
    # Corner posts
    for x in (-0.176, 0.176):
        base.add_box_collision(
            pose=sapien.Pose([x, -0.136, 0.112], [1, 0, 0, 0]),
            half_size=np.array([0.008, 0.008, 0.112]),
            material=pm,
            density=density,
        )
        base.add_box_visual(
            pose=sapien.Pose([x, -0.136, 0.112], [1, 0, 0, 0]),
            half_size=np.array([0.008, 0.008, 0.112]),
            material=vis_mat,
        )

    # ---- Drawer link: child with prismatic joint (slide along Y) ----
    # cabinet.xml: drawer_link pos 0 -0.008 0.112, joint axis 0 1 0, range -0.8 0
    # SAPIEN prismatic: slides along joint frame x-axis. Rotate joint so x -> world Y.
    drawer = builder.create_link_builder(base)
    drawer.set_name("drawer_link")
    drawer.set_joint_name("goal_slidey")
    # Joint: prismatic along Y. pose_in_parent: joint at drawer_link origin in base.
    # To slide along Y, joint x-axis must align with world Y -> rotate -90° around Z.
    q_joint = axangle2quat([0, 0, 1], -np.pi / 2)  # x-axis -> -Y, or pi/2 for +Y
    drawer.set_joint_properties(
        "prismatic",
        limits=[[-0.8, 0.0]],
        pose_in_parent=sapien.Pose([0, -0.008, 0.112], q_joint),
        pose_in_child=sapien.Pose([0, 0, 0], [1, 0, 0, 0]),
        friction=0.0,
        damping=50.0,
    )

    # Drawer geoms (in drawer link frame, from cabinet.xml)
    # drawer_bottom: pos 0 0 -0.072, size 0.152 0.136 0.008
    drawer.add_box_collision(
        pose=sapien.Pose([0, 0, -0.072], [1, 0, 0, 0]),
        half_size=np.array([0.152, 0.136, 0.008]),
        material=pm,
        density=density,
    )
    drawer.add_box_visual(
        pose=sapien.Pose([0, 0, -0.072], [1, 0, 0, 0]),
        half_size=np.array([0.152, 0.136, 0.008]),
        material=vis_mat,
    )
    # Front wall
    drawer.add_box_collision(
        pose=sapien.Pose([0, -0.128, 0.012], [1, 0, 0, 0]),
        half_size=np.array([0.152, 0.008, 0.08]),
        material=pm,
        density=density,
    )
    drawer.add_box_visual(
        pose=sapien.Pose([0, -0.128, 0.012], [1, 0, 0, 0]),
        half_size=np.array([0.152, 0.008, 0.08]),
        material=vis_mat,
    )
    # Back wall
    drawer.add_box_collision(
        pose=sapien.Pose([0, 0.112, 0.008], [1, 0, 0, 0]),
        half_size=np.array([0.176, 0.008, 0.064]),
        material=pm,
        density=density,
    )
    drawer.add_box_visual(
        pose=sapien.Pose([0, 0.112, 0.008], [1, 0, 0, 0]),
        half_size=np.array([0.176, 0.008, 0.064]),
        material=vis_mat,
    )
    # Left/Right walls
    for x in (-0.144, 0.144):
        drawer.add_box_collision(
            pose=sapien.Pose([x, 0, 0], [1, 0, 0, 0]),
            half_size=np.array([0.008, 0.128, 0.064]),
            material=pm,
            density=density,
        )
        drawer.add_box_visual(
            pose=sapien.Pose([x, 0, 0], [1, 0, 0, 0]),
            half_size=np.array([0.008, 0.128, 0.064]),
            material=vis_mat,
        )

    # Handles (3 capsules, MatLightWood) - visual only for simplicity
    handle_mat, _ = (
        create_material_with_texture("WoodLight") if use_texture else (vis_mat, False)
    )
    if handle_mat is None and not is_render_disabled():
        from sapien.render import RenderMaterial

        handle_mat = RenderMaterial()
        handle_mat.base_color = [0.7, 0.6, 0.4, 1.0]
    # Left handle: euler 1.571 0 0 -> axis Y, pos -0.0933 -0.152 0.024, radius 0.008 half_len 0.024
    drawer.add_capsule_visual(
        pose=sapien.Pose([-0.0933, -0.152, 0.024], [0.707, 0, 0, 0.707]),
        radius=0.008,
        half_length=0.024,
        material=handle_mat,
    )
    # Center handle: euler 0 1.57 0 -> axis X (SAPIEN capsule default), pos 0 -0.176 0.024
    drawer.add_capsule_visual(
        pose=sapien.Pose([0, -0.176, 0.024], [1, 0, 0, 0]),
        radius=0.008,
        half_length=0.0933,
        material=handle_mat,
    )
    # Right handle
    drawer.add_capsule_visual(
        pose=sapien.Pose([0.0933, -0.152, 0.024], [0.707, 0, 0, 0.707]),
        radius=0.008,
        half_length=0.024,
        material=handle_mat,
    )

    art = builder.build(fix_root_link=True)
    art.set_name(name)
    return art


class DrawerObject(SapienObjectBase):
    """
    Cabinet with sliding drawer. 1:1 BiXEmbodiment cabinet.xml.

    - Base: fixed cabinet frame
    - Drawer: prismatic joint along Y, range [-0.8, 0], closed at 0
    - Success: object in drawer cavity AND drawer closed (qpos > -0.01)
    """

    # Drawer cavity bounds in drawer link frame (for point-in-drawer check)
    _CAVITY_X = 0.14
    _CAVITY_Y_FRONT = -0.11
    _CAVITY_Y_BACK = 0.10
    _CAVITY_Z_BOTTOM = -0.06
    _CAVITY_Z_TOP = 0.05

    def __init__(
        self,
        scene: sapien.Scene,
        name: str = "drawer",
        friction: tuple[float, float, float] | None = None,
        density: float = 1000.0,
        use_texture: bool = True,
        texture_name: str = "WoodRed",
        pose: sapien.Pose | None = None,
    ):
        friction = friction or (1.0, 0.5, 0.0)
        art = _create_drawer_articulation(
            scene, name, friction, density, use_texture, texture_name
        )
        if pose is not None:
            art.set_pose(pose)
        # SapienObjectBase expects actor; Articulation has get_pose/set_pose
        super().__init__(art, name)
        self._articulation = art
        self.root_body = name
        self.body_size = np.array([0.4, 0.32, 0.24])
        self.bottom_offset = np.array([0, 0, -0.052])
        self.top_offset = np.array([0, 0, 0.052])
        self.horizontal_radius = 0.12

    @property
    def actor(self):
        return self._articulation

    def get_pose(self) -> sapien.Pose:
        return self._articulation.get_pose()

    def set_pose(self, pose: sapien.Pose) -> None:
        self._articulation.set_pose(pose)

    def get_drawer_qpos(self) -> float:
        """Drawer joint position. 0 = closed, -0.8 = open."""
        qpos = self._articulation.get_qpos()
        return float(qpos[0]) if qpos is not None and len(qpos) > 0 else 0.0

    def get_drawer_link_pose(self) -> sapien.Pose:
        """World pose of drawer link (for point-in-drawer check)."""
        links = self._articulation.get_links()
        for link in links:
            if link.get_name() == "drawer_link":
                return link.get_entity_pose()
        return self.get_pose()

    def is_drawer_closed(self, threshold: float = -0.01) -> bool:
        return self.get_drawer_qpos() > threshold

    def point_in_drawer(self, point_world: np.ndarray) -> bool:
        """Check if point is inside drawer cavity (in drawer link frame)."""
        drawer_pose = self.get_drawer_link_pose()
        p = np.array(point_world)
        # Transform to drawer frame
        R = drawer_pose.to_transformation_matrix()[:3, :3]
        t = drawer_pose.p
        local = R.T @ (p - t)
        return (
            -self._CAVITY_X < local[0] < self._CAVITY_X
            and self._CAVITY_Y_FRONT < local[1] < self._CAVITY_Y_BACK
            and self._CAVITY_Z_BOTTOM < local[2] < self._CAVITY_Z_TOP
        )
