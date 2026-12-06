"""Hammer object - cylinder handle + box head."""

import numpy as np
import sapien
from sapien.render import RenderMaterial

from cross_eef_sim.objects.primitives import SapienObjectBase
from cross_eef_sim.utils.assets import is_render_disabled


def _mat(color: list[float]) -> RenderMaterial | None:
    if is_render_disabled():
        return None
    m = RenderMaterial()
    if hasattr(m, "base_color"):
        m.base_color = color
    return m


class HammerObject(SapienObjectBase):
    """Hammer: cylinder handle + box head."""

    def __init__(
        self,
        scene: sapien.Scene,
        name: str,
        handle_radius: float = 0.015,
        handle_length: float = 0.20,
        handle_density: float = 150.0,
        handle_friction: tuple[float, float, float] = (4.0, 0.5, 0.0),
        head_density_ratio: float = 1.5,
        pose: sapien.Pose | None = None,
    ):
        head_size = np.array([0.04, 0.04, 0.04])
        head_density = handle_density * head_density_ratio
        half_length = handle_length / 2

        physical_material = scene.create_physical_material(
            static_friction=handle_friction[0],
            dynamic_friction=handle_friction[1],
            restitution=handle_friction[2],
        )

        builder = scene.create_actor_builder()
        builder.add_cylinder_collision(
            pose=sapien.Pose([0, 0, -half_length], [1, 0, 0, 0]),
            radius=handle_radius,
            half_length=half_length,
            material=physical_material,
            density=handle_density,
        )
        builder.add_cylinder_visual(
            pose=sapien.Pose([0, 0, -half_length], [1, 0, 0, 0]),
            radius=handle_radius,
            half_length=half_length,
            material=_mat([0.4, 0.3, 0.2, 1.0]),
        )
        builder.add_box_collision(
            pose=sapien.Pose([0, 0, half_length], [1, 0, 0, 0]),
            half_size=head_size / 2,
            material=physical_material,
            density=head_density,
        )
        builder.add_box_visual(
            pose=sapien.Pose([0, 0, half_length], [1, 0, 0, 0]),
            half_size=head_size / 2,
            material=_mat([0.3, 0.3, 0.3, 1.0]),
        )

        actor = builder.build(name=name)
        if pose is not None:
            actor.set_pose(pose)

        super().__init__(actor, name)
        self.root_body = name
