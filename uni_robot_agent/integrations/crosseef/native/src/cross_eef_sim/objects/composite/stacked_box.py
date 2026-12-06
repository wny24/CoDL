"""Stacked box object - two boxes stacked vertically."""

import numpy as np
import sapien
from sapien.render import RenderMaterial

from cross_eef_sim.objects.primitives import SapienObjectBase
from cross_eef_sim.utils.assets import create_material_with_texture, is_render_disabled


def _mat(color: list[float] | None) -> RenderMaterial | None:
    if is_render_disabled():
        return None
    if color is None:
        return None
    m = RenderMaterial()
    if hasattr(m, "base_color"):
        m.base_color = color
    return m


class StackedBoxObject(SapienObjectBase):
    """
    Two boxes stacked vertically.
    box_1_size, box_2_size are half-sizes (matching robosuite CompositeBodyObject).
    """

    def __init__(
        self,
        scene: sapien.Scene,
        name: str,
        box_1_size: tuple[float, float, float],
        box_2_size: tuple[float, float, float],
        box_1_rgba: tuple[float, float, float, float] | None = None,
        box_2_rgba: tuple[float, float, float, float] | None = None,
        box_1_material: str | None = None,
        box_2_material: str | None = None,
        density: float = 100.0,
        friction: tuple[float, float, float] | None = None,
        make_box_2_transparent: bool = False,
        pose: sapien.Pose | None = None,
    ):
        self.box_1_size = np.array(box_1_size)  # half-sizes
        self.box_2_size = np.array(box_2_size)  # half-sizes
        self.box_2_size_dims = box_2_size
        friction = friction or (1.0, 0.5, 0.0)
        box_1_rgba = box_1_rgba or (0.2, 0.1, 0.0, 1.0)
        box_2_rgba = box_2_rgba or (0.2, 0.1, 0.0, 1.0)

        mat1 = (
            create_material_with_texture(box_1_material)[0]
            if box_1_material
            else _mat(list(box_1_rgba))
        )
        mat2 = (
            create_material_with_texture(box_2_material)[0]
            if box_2_material
            else _mat(list(box_2_rgba))
        )

        half1 = self.box_1_size
        half2 = self.box_2_size
        h1, h2 = half1[2], half2[2]
        z_center = (h1 + h2) / 2
        b1_z = h1 - z_center
        b2_z = 2 * h1 + h2 - z_center

        physical_material = scene.create_physical_material(
            static_friction=friction[0],
            dynamic_friction=friction[1],
            restitution=friction[2],
        )

        builder = scene.create_actor_builder()
        builder.add_box_collision(
            pose=sapien.Pose([0, 0, b1_z], [1, 0, 0, 0]),
            half_size=half1,
            material=physical_material,
            density=density,
        )
        builder.add_box_visual(
            pose=sapien.Pose([0, 0, b1_z], [1, 0, 0, 0]),
            half_size=half1,
            material=mat1,
        )
        builder.add_box_collision(
            pose=sapien.Pose([0, 0, b2_z], [1, 0, 0, 0]),
            half_size=half2,
            material=physical_material,
            density=density,
        )
        builder.add_box_visual(
            pose=sapien.Pose([0, 0, b2_z], [1, 0, 0, 0]),
            half_size=half2,
            material=mat2,
        )

        actor = builder.build(name=name)
        if pose is not None:
            actor.set_pose(pose)

        super().__init__(actor, name)
        self.naming_prefix = ""  # For compatibility
        self.box_2 = type("Box2", (), {"root_body": f"{name}_box_2"})()
        self.box_2.root_body = f"{name}_box_2"
