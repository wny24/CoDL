"""Box pattern object - 3D pattern of unit boxes for assembly tasks."""

import numpy as np
import sapien
from sapien.render import RenderMaterial

from cross_eef_sim.objects.primitives import SapienObjectBase
from cross_eef_sim.utils.assets import create_material_with_texture, is_render_disabled


def _mat(
    color: list[float] | None, texture_name: str | None = None
) -> RenderMaterial | None:
    if is_render_disabled():
        return None
    if texture_name:
        mat, _ = create_material_with_texture(texture_name)
        return mat
    if color is None:
        return None
    m = RenderMaterial()
    if hasattr(m, "base_color"):
        m.base_color = color
    return m


class BoxPatternObject(SapienObjectBase):
    """Shape from 3D pattern of unit boxes. Pattern: (nz, nx, ny), 1=present, 0=absent."""

    def __init__(
        self,
        scene: sapien.Scene,
        name: str,
        unit_size: tuple[float, float, float],
        pattern: np.ndarray,
        rgba: tuple[float, float, float, float] | None = None,
        material: str | None = None,
        density: float = 100.0,
        friction: tuple[float, float, float] | None = None,
        pose: sapien.Pose | None = None,
    ):
        pattern = np.asarray(pattern)
        nz, nx, ny = pattern.shape
        unit_size = np.array(unit_size)
        total_size = np.array([nx * unit_size[0], ny * unit_size[1], nz * unit_size[2]])
        friction = friction or (1.0, 0.5, 0.0)
        rgba = rgba or (0.5, 0.5, 0.5, 1.0)
        vis_mat = _mat(list(rgba) if not material else None, material)

        physical_material = scene.create_physical_material(
            static_friction=friction[0],
            dynamic_friction=friction[1],
            restitution=friction[2],
        )

        builder = scene.create_actor_builder()
        half_unit = unit_size / 2
        for k in range(nz):
            for i in range(nx):
                for j in range(ny):
                    if pattern[k, i, j] > 0:
                        pos = np.array(
                            [
                                (i + 0.5) * unit_size[0] - total_size[0] / 2,
                                (j + 0.5) * unit_size[1] - total_size[1] / 2,
                                (k + 0.5) * unit_size[2] - total_size[2] / 2,
                            ]
                        )
                        builder.add_box_collision(
                            pose=sapien.Pose(pos, [1, 0, 0, 0]),
                            half_size=half_unit,
                            material=physical_material,
                            density=density,
                        )
                        builder.add_box_visual(
                            pose=sapien.Pose(pos, [1, 0, 0, 0]),
                            half_size=half_unit,
                            material=vis_mat,
                        )

        actor = builder.build(name=name)
        if pose is not None:
            actor.set_pose(pose)

        super().__init__(actor, name)
        self.total_size = total_size
        self.pattern = pattern
