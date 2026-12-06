"""Bin container object - four walls with open top."""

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


def create_bin(
    scene: sapien.Scene,
    name: str,
    bin_size: tuple[float, float, float] = (0.3, 0.3, 0.15),
    wall_thickness: float = 0.01,
    transparent_walls: bool = False,
    friction: tuple[float, float, float] | None = None,
    density: float = 1000.0,
    rgba: tuple[float, float, float, float] = (0.2, 0.1, 0.0, 1.0),
    use_texture: bool = False,
    texture_name: str = "WoodDark",
    pose: sapien.Pose | None = None,
    kinematic: bool = False,
) -> SapienObjectBase:
    """Create a bin: four walls + base, open top.

    Args:
        scene: SAPIEN scene
        name: Object name
        bin_size: (x, y, z) full outer dimensions
        wall_thickness: Wall thickness
        transparent_walls: If True, walls semi-transparent
        friction: Physical friction
        density: Density
        rgba: Color
        pose: Initial pose
        kinematic: If True, build as kinematic actor (pose from placement only; not pushed by contacts).

    Returns:
        Bin as SapienObjectBase
    """
    bin_size = np.array(bin_size)
    friction = friction or (1.0, 0.5, 0.0)
    wall_rgba = (
        (1.0, 1.0, 1.0, 0.3)
        if transparent_walls
        else (None if use_texture else list(rgba))
    )
    base_rgba = None if use_texture else list(rgba)
    wall_mat = (
        create_material_with_texture(texture_name)[0]
        if use_texture
        else _mat(wall_rgba)
    )
    base_mat = (
        create_material_with_texture(texture_name)[0]
        if use_texture
        else _mat(base_rgba)
    )

    physical_material = scene.create_physical_material(
        static_friction=friction[0],
        dynamic_friction=friction[1],
        restitution=friction[2],
    )

    builder = scene.create_actor_builder()

    # Base: centered at bottom
    base_half_z = wall_thickness / 2
    base_half_xy = (bin_size[:2] - wall_thickness) / 2
    base_half_size = np.array([base_half_xy[0], base_half_xy[1], base_half_z])
    base_pos = np.array([0, 0, -(bin_size[2] - wall_thickness) / 2 + base_half_z])
    builder.add_box_collision(
        pose=sapien.Pose(base_pos, [1, 0, 0, 0]),
        half_size=base_half_size,
        material=physical_material,
        density=density,
    )
    builder.add_box_visual(
        pose=sapien.Pose(base_pos, [1, 0, 0, 0]),
        half_size=base_half_size,
        material=base_mat,
    )

    # Four walls
    inner_half_x = (bin_size[0] - wall_thickness) / 2
    inner_half_y = (bin_size[1] - wall_thickness) / 2
    wall_half_z = bin_size[2] / 2
    wall_half_thick = wall_thickness / 2

    # Wall 0: -Y
    wall0_half = np.array([inner_half_x + wall_thickness, wall_half_thick, wall_half_z])
    wall0_pos = np.array([0, -inner_half_y - wall_half_thick, 0])
    builder.add_box_collision(
        pose=sapien.Pose(wall0_pos, [1, 0, 0, 0]),
        half_size=wall0_half,
        material=physical_material,
        density=density,
    )
    builder.add_box_visual(
        pose=sapien.Pose(wall0_pos, [1, 0, 0, 0]),
        half_size=wall0_half,
        material=wall_mat,
    )

    # Wall 1: -X
    wall1_half = np.array([wall_half_thick, inner_half_y + wall_thickness, wall_half_z])
    wall1_pos = np.array([-inner_half_x - wall_half_thick, 0, 0])
    builder.add_box_collision(
        pose=sapien.Pose(wall1_pos, [1, 0, 0, 0]),
        half_size=wall1_half,
        material=physical_material,
        density=density,
    )
    builder.add_box_visual(
        pose=sapien.Pose(wall1_pos, [1, 0, 0, 0]),
        half_size=wall1_half,
        material=wall_mat,
    )

    # Wall 2: +Y
    wall2_pos = np.array([0, inner_half_y + wall_half_thick, 0])
    builder.add_box_collision(
        pose=sapien.Pose(wall2_pos, [1, 0, 0, 0]),
        half_size=wall0_half,
        material=physical_material,
        density=density,
    )
    builder.add_box_visual(
        pose=sapien.Pose(wall2_pos, [1, 0, 0, 0]),
        half_size=wall0_half,
        material=wall_mat,
    )

    # Wall 3: +X
    wall3_pos = np.array([inner_half_x + wall_half_thick, 0, 0])
    builder.add_box_collision(
        pose=sapien.Pose(wall3_pos, [1, 0, 0, 0]),
        half_size=wall1_half,
        material=physical_material,
        density=density,
    )
    builder.add_box_visual(
        pose=sapien.Pose(wall3_pos, [1, 0, 0, 0]),
        half_size=wall1_half,
        material=wall_mat,
    )

    if kinematic:
        actor = builder.build_kinematic(name=name)
    else:
        actor = builder.build(name=name)
    if pose is not None:
        actor.set_pose(pose)

    obj = SapienObjectBase(actor, name)
    obj.bin_size = bin_size
    obj.wall_thickness = wall_thickness
    obj.root_body = name  # For compatibility with BiXEmbodiment reference
    return obj


class Bin(SapienObjectBase):
    """Bin container - four walls with open top."""

    def __init__(
        self,
        scene: sapien.Scene,
        name: str,
        bin_size: tuple[float, float, float] = (0.3, 0.3, 0.15),
        wall_thickness: float = 0.01,
        transparent_walls: bool = False,
        friction: tuple[float, float, float] | None = None,
        density: float = 1000.0,
        rgba: tuple[float, float, float, float] = (0.2, 0.1, 0.0, 1.0),
        use_texture: bool = False,
        texture_name: str = "WoodDark",
        pose: sapien.Pose | None = None,
        kinematic: bool = False,
    ):
        obj = create_bin(
            scene,
            name,
            bin_size,
            wall_thickness,
            transparent_walls,
            friction,
            density,
            rgba,
            use_texture=use_texture,
            texture_name=texture_name,
            pose=pose,
            kinematic=kinematic,
        )
        super().__init__(obj.actor, name)
        self.bin_size = np.array(bin_size)
        self.wall_thickness = wall_thickness
        self.root_body = name
