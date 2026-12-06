"""Load objects from mesh files with textures (1:1 BiXEmbodiment assets)."""

from pathlib import Path

import numpy as np
import sapien
from sapien.render import RenderMaterial

from cross_eef_sim.objects.primitives import (
    SapienObjectBase,
    _set_entity_collision_margin,
)
from cross_eef_sim.utils.assets import (
    get_object_path,
    create_material_with_texture,
    is_render_disabled,
)


def load_mesh_actor(
    scene: sapien.Scene,
    name: str,
    mesh_path: str | Path,
    texture_name: str | None = None,
    scale: float | tuple[float, float, float] = 1.0,
    density: float = 1000.0,
    friction: tuple[float, float, float] = (0.95, 0.4, 0.0),
    pose: sapien.Pose | None = None,
    use_coacd: bool | None = None,
    kinematic: bool = False,
) -> SapienObjectBase:
    """
    Load actor from mesh file with optional texture.

    Args:
        scene: SAPIEN scene
        name: Actor name
        mesh_path: Path relative to assets/objects/ (e.g. 'meshes/cap.obj')
        texture_name: Robosuite texture name (Ceramic, WoodDark, etc.)
        scale: Uniform or (x,y,z) scale
        density: Density
        friction: (static, dynamic, restitution)
        pose: Initial pose
        kinematic: If True, build as kinematic actor (no physics response).
    """
    path = Path(mesh_path) if not isinstance(mesh_path, Path) else mesh_path
    if not path.is_absolute():
        path = get_object_path(str(path))
    path = str(path)

    if isinstance(scale, (int, float)):
        scale = (scale, scale, scale)

    physical_material = scene.create_physical_material(
        static_friction=friction[0],
        dynamic_friction=friction[1],
        restitution=friction[2],
    )

    builder = scene.create_actor_builder()
    # STL: use CoACD if available and use_coacd is not False; else nonconvex (CoACD is slow)
    if use_coacd is None:
        try:
            import coacd  # noqa: F401

            use_coacd = True
        except ImportError:
            use_coacd = False

    if use_coacd:
        try:
            builder.add_multiple_convex_collisions_from_file(
                filename=path,
                scale=scale,
                density=density,
                material=physical_material,
                decomposition="coacd",
            )
        except Exception:
            builder.add_nonconvex_collision_from_file(
                path, scale=scale, density=density, material=physical_material
            )
    else:
        builder.add_nonconvex_collision_from_file(
            path, scale=scale, density=density, material=physical_material
        )
    mat = None
    if texture_name:
        mat, _ = create_material_with_texture(texture_name)
    builder.add_visual_from_file(path, scale=scale, material=mat)

    if kinematic:
        actor = builder.build_kinematic(name=name)
    else:
        actor = builder.build(name=name)
    if not kinematic:
        _set_entity_collision_margin(actor)
    if pose is not None:
        actor.set_pose(pose)

    return SapienObjectBase(actor, name)


def load_partnet_mouse(
    scene: sapien.Scene,
    name: str = "mouse",
    scale: float = 0.12,
    density: float = 200.0,
    friction: tuple[float, float, float] = (0.95, 0.4, 0.0),
    pose: sapien.Pose | None = None,
) -> SapienObjectBase:
    """
    Load mouse from PartNet-Mobility 103023.
    Base body parts only (no scroll wheel). Bbox ~1.06 x 0.69 x 1.93; scale 0.12 -> ~0.13 x 0.08 x 0.23.
    """
    base_dir = get_object_path("partnet_mobility/103023")
    scale_tuple = (scale, scale, scale)

    physical_material = scene.create_physical_material(
        static_friction=friction[0],
        dynamic_friction=friction[1],
        restitution=friction[2],
    )

    # PartNet 103023: Y-up; rotate +90° around X so mouse stands on table (Z-up)
    upright = sapien.Pose([0, 0, 0], [0.70710678, 0.70710678, 0, 0])

    # base_body: original-4, 3, 2, 8, 5, 6, 7
    mesh_rel_paths = [
        "textured_objs/original-4.obj",
        "textured_objs/original-3.obj",
        "textured_objs/original-2.obj",
        "textured_objs/original-8.obj",
        "textured_objs/original-5.obj",
        "textured_objs/original-6.obj",
        "textured_objs/original-7.obj",
    ]

    builder = scene.create_actor_builder()
    for rel in mesh_rel_paths:
        path = str(base_dir / rel)
        builder.add_convex_collision_from_file(
            filename=path,
            pose=upright,
            scale=scale_tuple,
            density=density,
            material=physical_material,
        )
        builder.add_visual_from_file(path, scale=scale_tuple, pose=upright)

    actor = builder.build(name=name)
    _set_entity_collision_margin(actor)
    if pose is not None:
        actor.set_pose(pose)

    obj = SapienObjectBase(actor, name)
    # PartNet Y-up: bbox min_y=-0.272 (base_body only); bottom offset = 0.346 * scale
    obj.mouse_bottom_offset = 0.346 * scale
    return obj


def load_water_bottle(
    scene: sapien.Scene,
    name: str = "bottle",
    scale: float = 0.08,
    density: float = 200.0,
    friction: tuple[float, float, float] = (0.95, 0.4, 0.0),
    pose: sapien.Pose | None = None,
) -> SapienObjectBase:
    """
    Load water bottle from PartNet-Mobility 4064 (model_cat: Bottle).
    Body + neck only (no lid). Bounding box ~0.53 x 1.83 x 0.53; scale 0.08 -> ~0.04 x 0.15 x 0.04.
    """
    base_dir = get_object_path("partnet_mobility/4064")
    scale_tuple = (scale, scale, scale)

    physical_material = scene.create_physical_material(
        static_friction=friction[0],
        dynamic_friction=friction[1],
        restitution=friction[2],
    )

    # PartNet 4064: Y-up; rotate +90° around X so bottle stands upright (Z-up)
    upright = sapien.Pose([0, 0, 0], [0.70710678, 0.70710678, 0, 0])

    # Body: original-4, 3, 8, 6, 2. Neck: original-5. (no lid original-7)
    mesh_rel_paths = [
        "textured_objs/original-4.obj",
        "textured_objs/original-3.obj",
        "textured_objs/original-8.obj",
        "textured_objs/original-6.obj",
        "textured_objs/original-2.obj",
        "textured_objs/original-5.obj",
    ]

    builder = scene.create_actor_builder()
    for rel in mesh_rel_paths:
        path = str(base_dir / rel)
        builder.add_convex_collision_from_file(
            filename=path,
            pose=upright,
            scale=scale_tuple,
            density=density,
            material=physical_material,
        )
        builder.add_visual_from_file(path, scale=scale_tuple, pose=upright)

    actor = builder.build(name=name)
    _set_entity_collision_margin(actor)
    if pose is not None:
        actor.set_pose(pose)

    obj = SapienObjectBase(actor, name)
    # Bbox Y: -0.837 to 0.997; bottom offset from center = 0.837 * scale
    obj.bottle_height = 1.83 * scale
    obj.bottle_bottom_offset = 0.837 * scale
    return obj


# PartNet 4084 mesh bounds (Y-up, unscaled) — used for placement.
# new-1.obj (main body): Y=[-0.8513, 0.3789]
# new-3.obj (threaded neck): Y=[0.3279, 0.6992]
_BODY_NECK_OVERLAP_START = 0.3279  # where neck mesh begins overlapping cap thread region
_BODY_MAIN_Y_MAX = 0.3789  # top of main body (below thread start)
_BODY_MAIN_Y_MIN = -0.8513  # bottom of main body
_CAP_Y_MIN = 0.3789  # cap bottom (matches body main top, threaded region starts above)
_CAP_Y_MAX = 0.7718  # cap top


def load_twist_bottle_body(
    scene: sapien.Scene,
    name: str = "bottle",
    scale: float = 0.18,
    density: float = 200.0,
    friction: tuple[float, float, float] = (0.95, 0.4, 0.0),
    pose: sapien.Pose | None = None,
    kinematic: bool = False,
    exclude_neck_collision: bool = True,
) -> SapienObjectBase:
    """
    Load bottle body from PartNet-Mobility 4084 (model_cat: Bottle).

    Body: semi-transparent red. When *kinematic* and *exclude_neck_collision*,
    the threaded neck (new-3.obj) is visual-only — the cap rests on the body top
    without the threaded collision mesh interpenetration that freezes the solver.
    """
    base_dir = get_object_path("partnet_mobility/4084")
    scale_tuple = (scale, scale, scale)

    physical_material = scene.create_physical_material(
        static_friction=friction[0],
        dynamic_friction=friction[1],
        restitution=friction[2],
    )

    # Semi-transparent red per bottle_cap.xml base_geom
    body_mat = None
    if not is_render_disabled():
        body_mat = RenderMaterial()
        body_mat.base_color = [0.9, 0.3, 0.3, 0.7]

    # PartNet 4084: Y-up; rotate +90° around X so bottle stands upright (Z-up)
    upright = sapien.Pose([0, 0, 0], [0.70710678, 0.70710678, 0, 0])

    # meshes that should always be collision+visual (main body + bottom rings)
    body_mesh_rel_paths = [
        "textured_objs/new-1.obj",
        "textured_objs/original-4.obj",
        "textured_objs/original-39.obj",
        "textured_objs/original-18.obj",
        "textured_objs/original-32.obj",
        "textured_objs/original-25.obj",
        "textured_objs/original-11.obj",
    ]
    # threaded neck — collision-optional (visual always included)
    neck_mesh_rel = "textured_objs/new-3.obj"

    builder = scene.create_actor_builder()
    for rel in body_mesh_rel_paths:
        path = str(base_dir / rel)
        builder.add_convex_collision_from_file(
            filename=path,
            pose=upright,
            scale=scale_tuple,
            material=physical_material,
            density=density,
        )
        builder.add_visual_from_file(
            filename=path,
            pose=upright,
            scale=scale_tuple,
            material=body_mat,
        )

    # Neck: always add visual; optionally skip collision to avoid thread interpenetration
    neck_path = str(base_dir / neck_mesh_rel)
    if not exclude_neck_collision:
        builder.add_convex_collision_from_file(
            filename=neck_path,
            pose=upright,
            scale=scale_tuple,
            material=physical_material,
            density=density,
        )
    builder.add_visual_from_file(
        filename=neck_path,
        pose=upright,
        scale=scale_tuple,
        material=body_mat,
    )

    if kinematic:
        actor = builder.build_kinematic(name=name)
    else:
        actor = builder.build(name=name)
        _set_entity_collision_margin(actor)
    if pose is not None:
        actor.set_pose(pose)

    obj = SapienObjectBase(actor, name)
    obj.bottle_bottom_offset = -_BODY_MAIN_Y_MIN * scale  # bottom Z offset from origin
    obj.bottle_body_top = _BODY_MAIN_Y_MAX * scale  # top of main body (above origin)
    obj.bottle_neck_top = 0.6992 * scale  # top of neck (above origin)
    return obj


def load_twist_bottle_cap(
    scene: sapien.Scene,
    name: str = "cap",
    scale: float = 0.18,
    density: float = 100.0,
    friction: tuple[float, float, float] = (0.95, 0.4, 0.0),
    pose: sapien.Pose | None = None,
) -> SapienObjectBase:
    """
    Load bottle cap (lid) from PartNet-Mobility 4084.

    Cap has texture (map_Kd) per original-1.mtl. Same scale as body for correct fit.
    """
    base_dir = get_object_path("partnet_mobility/4084")
    path = str(base_dir / "textured_objs/original-1.obj")
    scale_tuple = (scale, scale, scale)

    physical_material = scene.create_physical_material(
        static_friction=friction[0],
        dynamic_friction=friction[1],
        restitution=friction[2],
    )

    # PartNet lid: Y-up; rotate +90° around X to match body orientation
    upright = sapien.Pose([0, 0, 0], [0.70710678, 0.70710678, 0, 0])

    builder = scene.create_actor_builder()
    builder.add_convex_collision_from_file(
        filename=path,
        pose=upright,
        scale=scale_tuple,
        material=physical_material,
        density=density,
    )
    # No material override: use OBJ+MTL (original-1.mtl has map_Kd texture)
    builder.add_visual_from_file(
        filename=path,
        pose=upright,
        scale=scale_tuple,
    )

    actor = builder.build(name=name)
    _set_entity_collision_margin(actor)
    if pose is not None:
        actor.set_pose(pose)

    obj = SapienObjectBase(actor, name)
    obj.cap_bottom = _CAP_Y_MIN * scale  # cap bottom Z offset from origin
    obj.cap_top = _CAP_Y_MAX * scale  # cap top Z offset from origin
    return obj


def load_blender_object(
    scene: sapien.Scene,
    name: str,
    objaverse_path: str,
    scale: float = 1.0,
    density: float = 100.0,
    friction: tuple[float, float, float] = (1.0, 0.8, 0.0),
    pose: sapien.Pose | None = None,
) -> SapienObjectBase:
    """
    Load objaverse object (e.g. mug_1) with scale.
    1:1 BiXEmbodiment BlenderObject: mjcf_path like objaverse/mug_1/model.xml, scale=1.5.
    Uses visual mesh for both collision and visual.
    """
    # objaverse model.xml uses scale 0.115 on mesh; we apply additional scale
    base_scale = 0.115
    total_scale = base_scale * scale
    scale_tuple = (total_scale, total_scale, total_scale)
    mesh_path = f"{objaverse_path}/visual/model_normalized_0.obj"
    return load_mesh_actor(
        scene=scene,
        name=name,
        mesh_path=mesh_path,
        texture_name=None,  # objaverse has embedded texture via material
        scale=scale_tuple,
        density=density,
        friction=friction,
        pose=pose,
    )


# Kenney Food Kit 2.0 meshes are Y-up and have their local origin at the
# bottom of the object.  The loaders below use the mesh as a render asset and
# intentionally simple collision geometry for stable manipulation.
_KENNEY_UPRIGHT = sapien.Pose([0, 0, 0], [0.70710678, 0.70710678, 0, 0])
_CYLINDER_Z = sapien.Pose([0, 0, 0], [0.70710678, 0, 0.70710678, 0])


def _kenney_path(name: str) -> str:
    return str(get_object_path(f"kenney_food_kit/{name}.obj"))


def _kenney_visual_pose(height: float) -> sapien.Pose:
    return sapien.Pose([0, 0, -float(height) / 2.0], _KENNEY_UPRIGHT.q)


def _physical_material(
    scene: sapien.Scene,
    friction: tuple[float, float, float],
):
    return scene.create_physical_material(
        static_friction=friction[0],
        dynamic_friction=friction[1],
        restitution=friction[2],
    )


def _build_actor(builder, name: str, *, kinematic: bool):
    return builder.build_kinematic(name=name) if kinematic else builder.build(name=name)


def _wrap_kenney_actor(
    actor,
    name: str,
    *,
    height: float,
    radius: float,
    bottom_offset: float,
    kinematic: bool,
) -> SapienObjectBase:
    if not kinematic:
        _set_entity_collision_margin(actor)
    obj = SapienObjectBase(actor, name)
    obj.height = float(height)
    obj.radius = float(radius)
    obj.bottom_offset = float(bottom_offset)
    return obj


def load_kenney_mug(
    scene: sapien.Scene,
    name: str = "mug",
    scale: float = 0.35,
    density: float = 700.0,
    friction: tuple[float, float, float] = (2.0, 1.5, 0.0),
    pose: sapien.Pose | None = None,
    kinematic: bool = True,
) -> SapienObjectBase:
    """Load Kenney Food Kit mug with a hollow box-wall collision proxy."""
    height = 0.2734 * scale
    bottom_offset = height / 2.0
    outer_half = 0.12 * scale
    wall = 0.018 * scale
    handle_half = np.array([0.045 * scale, 0.018 * scale, 0.080 * scale])
    handle_center = np.array([0.165 * scale, 0.0, 0.0])
    mat = _physical_material(scene, friction)

    builder = scene.create_actor_builder()
    wall_z = height / 2.0
    base_half = np.array([outer_half, outer_half, wall / 2.0])
    builder.add_box_collision(
        pose=sapien.Pose([0, 0, -wall_z + wall / 2.0], [1, 0, 0, 0]),
        half_size=base_half,
        material=mat,
        density=density,
    )
    for pos, half in [
        (
            [outer_half - wall / 2.0, 0, 0],
            [wall / 2.0, outer_half, wall_z],
        ),
        (
            [-outer_half + wall / 2.0, 0, 0],
            [wall / 2.0, outer_half, wall_z],
        ),
        (
            [0, outer_half - wall / 2.0, 0],
            [outer_half, wall / 2.0, wall_z],
        ),
        (
            [0, -outer_half + wall / 2.0, 0],
            [outer_half, wall / 2.0, wall_z],
        ),
    ]:
        builder.add_box_collision(
            pose=sapien.Pose(pos, [1, 0, 0, 0]),
            half_size=np.asarray(half),
            material=mat,
            density=density,
        )
    builder.add_box_collision(
        pose=sapien.Pose(handle_center, [1, 0, 0, 0]),
        half_size=handle_half,
        material=mat,
        density=density,
    )
    builder.add_visual_from_file(
        filename=_kenney_path("mug"),
        pose=_kenney_visual_pose(height),
        scale=(scale, scale, scale),
    )
    actor = _build_actor(builder, name, kinematic=kinematic)
    if pose is not None:
        actor.set_pose(pose)
    obj = _wrap_kenney_actor(
        actor,
        name,
        height=height,
        radius=outer_half,
        bottom_offset=bottom_offset,
        kinematic=kinematic,
    )
    obj.inner_radius = float(max(0.0, outer_half - wall))
    obj.wall_thickness = float(wall)
    return obj


def load_kenney_spoon(
    scene: sapien.Scene,
    name: str = "spoon",
    scale: float = 0.35,
    density: float = 350.0,
    friction: tuple[float, float, float] = (2.5, 1.8, 0.0),
    pose: sapien.Pose | None = None,
    kinematic: bool = False,
) -> SapienObjectBase:
    """Load Kenney Food Kit spoon with a thin handle+bowl collision proxy."""
    length = 0.4796 * scale
    width = 0.1200 * scale
    thickness = 0.0278 * scale
    mat = _physical_material(scene, friction)

    builder = scene.create_actor_builder()
    handle_half = np.array([0.145 * scale, 0.012 * scale, 0.007 * scale])
    handle_center = np.array([-0.075 * scale, 0.0, 0.0])
    builder.add_box_collision(
        pose=sapien.Pose(handle_center, [1, 0, 0, 0]),
        half_size=handle_half,
        material=mat,
        density=density,
    )
    builder.add_sphere_collision(
        pose=sapien.Pose([0.155 * scale, 0.0, 0.0], [1, 0, 0, 0]),
        radius=0.050 * scale,
        material=mat,
        density=density,
    )
    builder.add_visual_from_file(
        filename=_kenney_path("utensil-spoon"),
        pose=_kenney_visual_pose(thickness),
        scale=(scale, scale, scale),
    )
    actor = _build_actor(builder, name, kinematic=kinematic)
    if pose is not None:
        actor.set_pose(pose)
    obj = _wrap_kenney_actor(
        actor,
        name,
        height=thickness,
        radius=width / 2.0,
        bottom_offset=thickness / 2.0,
        kinematic=kinematic,
    )
    obj.length = float(length)
    obj.width = float(width)
    return obj


def load_kenney_plate(
    scene: sapien.Scene,
    name: str = "plate",
    scale: float = 0.32,
    density: float = 900.0,
    friction: tuple[float, float, float] = (1.8, 1.2, 0.0),
    pose: sapien.Pose | None = None,
    kinematic: bool = True,
) -> SapienObjectBase:
    """Load Kenney Food Kit plate with a shallow cylinder collision proxy."""
    height = 0.0900 * scale
    radius = 0.4200 * scale
    mat = _physical_material(scene, friction)

    builder = scene.create_actor_builder()
    builder.add_cylinder_collision(
        pose=_CYLINDER_Z,
        radius=radius,
        half_length=height / 2.0,
        material=mat,
        density=density,
    )
    builder.add_visual_from_file(
        filename=_kenney_path("plate"),
        pose=_kenney_visual_pose(height),
        scale=(scale, scale, scale),
    )
    actor = _build_actor(builder, name, kinematic=kinematic)
    if pose is not None:
        actor.set_pose(pose)
    return _wrap_kenney_actor(
        actor,
        name,
        height=height,
        radius=radius,
        bottom_offset=height / 2.0,
        kinematic=kinematic,
    )


def load_kenney_fruit(
    scene: sapien.Scene,
    fruit: str,
    name: str | None = None,
    scale: float = 0.42,
    density: float = 450.0,
    friction: tuple[float, float, float] = (2.5, 1.8, 0.0),
    pose: sapien.Pose | None = None,
    kinematic: bool = False,
) -> SapienObjectBase:
    """Load ``apple`` or ``orange`` from Kenney Food Kit using sphere collision."""
    if fruit not in {"apple", "orange"}:
        raise ValueError(f"Unsupported Kenney fruit: {fruit!r}")
    if name is None:
        name = fruit
    if fruit == "apple":
        radius = 0.0981 * scale
        height = 0.1908 * scale
    else:
        radius = 0.0848 * scale
        height = 0.1672 * scale
    mat = _physical_material(scene, friction)

    builder = scene.create_actor_builder()
    builder.add_sphere_collision(
        pose=sapien.Pose([0, 0, 0], [1, 0, 0, 0]),
        radius=radius,
        material=mat,
        density=density,
    )
    builder.add_visual_from_file(
        filename=_kenney_path(fruit),
        pose=_kenney_visual_pose(height),
        scale=(scale, scale, scale),
    )
    actor = _build_actor(builder, name, kinematic=kinematic)
    if pose is not None:
        actor.set_pose(pose)
    return _wrap_kenney_actor(
        actor,
        name,
        height=height,
        radius=radius,
        bottom_offset=radius,
        kinematic=kinematic,
    )
