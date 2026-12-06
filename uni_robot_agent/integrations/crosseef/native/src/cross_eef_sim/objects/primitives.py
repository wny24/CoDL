"""Primitive objects (box, cylinder, sphere) for SAPIEN."""

import numpy as np
import sapien
from sapien.render import RenderMaterial

from cross_eef_sim.utils.assets import create_material_with_texture, is_render_disabled


def _make_material(
    color: list[float] | None = None, texture_name: str | None = None
) -> RenderMaterial | None:
    """Create RenderMaterial with optional base color or texture."""
    if is_render_disabled():
        return None
    if texture_name:
        base_color = tuple(color) if color else None
        mat, _ = create_material_with_texture(texture_name, base_color=base_color)
        return mat
    if color is None:
        return None
    mat = RenderMaterial()
    if hasattr(mat, "base_color"):
        mat.base_color = color
    return mat


def _set_entity_collision_margin(
    actor: sapien.Entity,
    contact_offset: float = 0.003,
    rest_offset: float = 0.0,
) -> None:
    """Shrink collision margins to reduce premature contacts on small objects."""
    if not hasattr(actor, "components"):
        return
    for comp in actor.components:
        if not hasattr(comp, "get_collision_shapes"):
            continue
        for shape in comp.get_collision_shapes():
            try:
                shape.set_rest_offset(float(rest_offset))
                # PhysX requires contact_offset > rest_offset.
                shape.set_contact_offset(float(max(contact_offset, rest_offset + 1e-4)))
            except Exception:
                continue


class SapienObjectBase:
    """Base wrapper for SAPIEN Actor with object interface."""

    def __init__(self, actor, name: str):
        self._actor = actor
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def actor(self):
        return self._actor

    def get_pose(self) -> sapien.Pose:
        return self._actor.get_pose()

    def set_pose(self, pose: sapien.Pose) -> None:
        self._actor.set_pose(pose)

    def get_position(self) -> np.ndarray:
        return self._actor.get_pose().p

    def get_quat(self) -> np.ndarray:
        return self._actor.get_pose().q  # wxyz


def create_box(
    scene: sapien.Scene,
    half_size: np.ndarray | tuple[float, float, float],
    pose: sapien.Pose | None = None,
    color: list[float] | None = None,
    density: float = 1000.0,
    friction: tuple[float, float, float] = (1.0, 0.5, 0.0),
    name: str = "box",
    kinematic: bool = False,
    material: str | None = None,
) -> SapienObjectBase:
    """Create a box object. material: texture name (WoodRed, etc.) for 1:1 BiXEmbodiment."""
    half_size = np.asarray(half_size)
    if color is None and not material:
        color = [0.8, 0.6, 0.4, 1.0]
    if pose is None:
        pose = sapien.Pose([0, 0, 0], [1, 0, 0, 0])

    physical_material = scene.create_physical_material(
        static_friction=friction[0],
        dynamic_friction=friction[1],
        restitution=friction[2],
    )

    builder = scene.create_actor_builder()
    builder.add_box_collision(
        half_size=half_size,
        material=physical_material,
        density=density,
    )
    vis_mat = _make_material(color, material)
    builder.add_box_visual(half_size=half_size, material=vis_mat)

    if kinematic:
        actor = builder.build_kinematic(name=name)
    else:
        actor = builder.build(name=name)
    _set_entity_collision_margin(actor)
    actor.set_pose(pose)
    return SapienObjectBase(actor, name)


def create_cylinder(
    scene: sapien.Scene,
    radius: float,
    half_length: float,
    pose: sapien.Pose | None = None,
    color: list[float] | None = None,
    density: float = 1000.0,
    friction: tuple[float, float, float] = (1.0, 0.5, 0.0),
    name: str = "cylinder",
    kinematic: bool = False,
    material: str | None = None,
) -> SapienObjectBase:
    """Create a cylinder object (axis along Z, upright on table). material: texture name (Can, Metal, etc.)."""
    if color is None and not material:
        color = [0.6, 0.6, 0.8, 1.0]
    if pose is None:
        pose = sapien.Pose([0, 0, 0], [1, 0, 0, 0])

    physical_material = scene.create_physical_material(
        static_friction=friction[0],
        dynamic_friction=friction[1],
        restitution=friction[2],
    )

    # PhysX cylinder default axis is X; rotate 90° around Y so axis becomes Z (upright)
    upright_pose = sapien.Pose([0, 0, 0], [0.70710678, 0, 0.70710678, 0])

    builder = scene.create_actor_builder()
    builder.add_cylinder_collision(
        pose=upright_pose,
        radius=radius,
        half_length=half_length,
        material=physical_material,
        density=density,
    )
    vis_mat = _make_material(color, material)
    builder.add_cylinder_visual(
        pose=upright_pose,
        radius=radius,
        half_length=half_length,
        material=vis_mat,
    )

    if kinematic:
        actor = builder.build_kinematic(name=name)
    else:
        actor = builder.build(name=name)
    _set_entity_collision_margin(actor)
    actor.set_pose(pose)
    return SapienObjectBase(actor, name)


def create_sphere(
    scene: sapien.Scene,
    radius: float,
    pose: sapien.Pose | None = None,
    color: list[float] | None = None,
    density: float = 1000.0,
    friction: tuple[float, float, float] = (1.0, 0.5, 0.0),
    name: str = "sphere",
    kinematic: bool = False,
    material: str | None = None,
) -> SapienObjectBase:
    """Create a sphere primitive."""
    if color is None and not material:
        color = [0.75, 0.65, 0.95, 1.0]
    if pose is None:
        pose = sapien.Pose([0, 0, 0], [1, 0, 0, 0])

    physical_material = scene.create_physical_material(
        static_friction=friction[0],
        dynamic_friction=friction[1],
        restitution=friction[2],
    )

    builder = scene.create_actor_builder()
    builder.add_sphere_collision(
        radius=float(radius),
        material=physical_material,
        density=density,
    )
    vis_mat = _make_material(color, material)
    builder.add_sphere_visual(radius=float(radius), material=vis_mat)

    if kinematic:
        actor = builder.build_kinematic(name=name)
    else:
        actor = builder.build(name=name)
    _set_entity_collision_margin(actor)
    actor.set_pose(pose)
    return SapienObjectBase(actor, name)


class BoxObject(SapienObjectBase):
    """Box object for manipulation. material: texture name for 1:1 BiXEmbodiment."""

    def __init__(
        self,
        scene: sapien.Scene,
        name: str,
        size: tuple[float, float, float],
        pose: sapien.Pose | None = None,
        rgba: tuple[float, float, float, float] | None = None,
        density: float = 100.0,
        friction: tuple[float, float, float] | None = None,
        material: str | None = None,
    ):
        half_size = np.array(size) / 2
        color = list(rgba) if rgba and not material else None
        if color is None and not material:
            color = [0.8, 0.6, 0.4, 1.0]
        fric = friction or (1.0, 0.5, 0.0)
        obj = create_box(
            scene,
            half_size,
            pose,
            color,
            density,
            fric,
            name,
            kinematic=False,
            material=material,
        )
        super().__init__(obj.actor, name)
        self.size = np.array(size)
        self.half_size = half_size

    def analytic_grasp_spec(self) -> dict:
        """Return shape parameters used by analytic grasp diagnostics."""
        pose = self.get_pose()
        return {
            "type": "box",
            "pose": (np.asarray(pose.p), np.asarray(pose.q)),
            "size": self.size.copy(),
            "half_extents": self.half_size.copy(),
            "radius": float(np.linalg.norm(self.half_size) / np.sqrt(3.0)),
        }


class CylinderObject(SapienObjectBase):
    """Cylinder object for manipulation. material: texture name (Can, Metal, etc.)."""

    def __init__(
        self,
        scene: sapien.Scene,
        name: str,
        radius: float,
        height: float,
        pose: sapien.Pose | None = None,
        rgba: tuple[float, float, float, float] | None = None,
        density: float = 100.0,
        friction: tuple[float, float, float] | None = None,
        material: str | None = None,
    ):
        half_length = height / 2
        color = list(rgba) if rgba else None
        if color is None:
            color = [0.6, 0.6, 0.8, 1.0]
        fric = friction or (1.0, 0.5, 0.0)
        obj = create_cylinder(
            scene,
            radius,
            half_length,
            pose,
            color,
            density,
            fric,
            name,
            kinematic=False,
            material=material,
        )
        super().__init__(obj.actor, name)
        self.radius = radius
        self.height = height
        self.half_length = half_length

    def analytic_grasp_spec(self) -> dict:
        """Return shape parameters used by analytic grasp diagnostics."""
        pose = self.get_pose()
        return {
            "type": "cylinder",
            "pose": (np.asarray(pose.p), np.asarray(pose.q)),
            "radius": float(self.radius),
            "height": float(self.height),
            "half_length": float(self.half_length),
        }


class SphereObject(SapienObjectBase):
    """Sphere object for manipulation."""

    def __init__(
        self,
        scene: sapien.Scene,
        name: str,
        radius: float,
        pose: sapien.Pose | None = None,
        rgba: tuple[float, float, float, float] | None = None,
        density: float = 100.0,
        friction: tuple[float, float, float] | None = None,
        material: str | None = None,
    ):
        color = list(rgba) if rgba and not material else None
        fric = friction or (1.0, 0.5, 0.0)
        obj = create_sphere(
            scene,
            radius,
            pose,
            color,
            density,
            fric,
            name,
            kinematic=False,
            material=material,
        )
        super().__init__(obj.actor, name)
        self.radius = float(radius)

    def analytic_grasp_spec(self) -> dict:
        """Return shape parameters used by analytic grasp diagnostics."""
        pose = self.get_pose()
        return {
            "type": "sphere",
            "pose": (np.asarray(pose.p), np.asarray(pose.q)),
            "radius": float(self.radius),
            "size": np.array([2 * self.radius] * 3, dtype=np.float32),
        }
