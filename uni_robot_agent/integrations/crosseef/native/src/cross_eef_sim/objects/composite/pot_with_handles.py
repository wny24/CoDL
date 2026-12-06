"""Pot/tray with two handles for lift task."""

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


class PotWithHandlesObject(SapienObjectBase):
    """Pot/tray with two U-shaped handles for bimanual lift. 1:1 robosuite TwoArmLift."""

    def __init__(
        self,
        scene: sapien.Scene,
        name: str,
        body_half_size: tuple[float, float, float] = (0.07, 0.07, 0.07),
        thickness: float = 0.01,
        handle_radius: float = 0.01,
        handle_length: float = 0.09,
        handle_width: float = 0.09,
        solid_handle: bool = False,
        rgba_body: tuple[float, float, float, float] = (0.9, 0.2, 0.1, 1.0),
        rgba_handle_0: tuple[float, float, float, float] = (0.2, 0.6, 0.2, 1.0),
        rgba_handle_1: tuple[float, float, float, float] = (0.2, 0.3, 0.8, 1.0),
        pose: sapien.Pose | None = None,
    ):
        body_half = np.array(body_half_size)
        t = thickness
        physical_material = scene.create_physical_material(
            static_friction=1.0, dynamic_friction=0.5, restitution=0.0
        )

        builder = scene.create_actor_builder()

        # Body: base + 4 walls (hollow pot/tray, 1:1 robosuite)
        # Base: thin box at bottom
        base_z = -body_half[2] + t / 2
        base_half = np.array([body_half[0], body_half[1], t / 2])
        builder.add_box_collision(
            pose=sapien.Pose([0, 0, base_z], [1, 0, 0, 0]),
            half_size=base_half,
            material=physical_material,
            density=100.0,
        )
        builder.add_box_visual(
            pose=sapien.Pose([0, 0, base_z], [1, 0, 0, 0]),
            half_size=base_half,
            material=_mat(list(rgba_body)),
        )
        # 4 walls: left (-y), back (-x), right (+y), front (+x)
        wall_inset = body_half - t / 2
        walls = [
            ([0, -wall_inset[1], 0], [body_half[0], t / 2, body_half[2]]),
            ([-wall_inset[0], 0, 0], [t / 2, body_half[1], body_half[2]]),
            ([0, wall_inset[1], 0], [body_half[0], t / 2, body_half[2]]),
            ([wall_inset[0], 0, 0], [t / 2, body_half[1], body_half[2]]),
        ]
        for pos, half in walls:
            builder.add_box_collision(
                pose=sapien.Pose(pos, [1, 0, 0, 0]),
                half_size=np.array(half),
                material=physical_material,
                density=100.0,
            )
            builder.add_box_visual(
                pose=sapien.Pose(pos, [1, 0, 0, 0]),
                half_size=np.array(half),
                material=_mat(list(rgba_body)),
            )

        # Handles on Y axis (left/right), U-shaped: main bar + 2 side bars
        handle_z = body_half[2] - handle_radius
        main_bar_half = np.array(
            [handle_width / 2 + handle_radius, handle_radius, handle_radius]
        )
        side_bar_half = np.array([handle_radius, handle_length / 2, handle_radius])

        for i, (handle_side, rgba) in enumerate(
            zip([1.0, -1.0], [rgba_handle_0, rgba_handle_1])
        ):
            handle_center = np.array(
                [0, handle_side * (body_half[1] + handle_length), handle_z]
            )
            if solid_handle:
                # Single box handle
                bar_half = np.array(
                    [handle_width / 2, handle_length / 2, handle_radius]
                )
                builder.add_box_collision(
                    pose=sapien.Pose(handle_center, [1, 0, 0, 0]),
                    half_size=bar_half,
                    material=physical_material,
                    density=100.0,
                )
                builder.add_box_visual(
                    pose=sapien.Pose(handle_center, [1, 0, 0, 0]),
                    half_size=bar_half,
                    material=_mat(list(rgba)),
                )
            else:
                # Hollow: center bar + 2 side bars
                builder.add_box_collision(
                    pose=sapien.Pose(handle_center, [1, 0, 0, 0]),
                    half_size=main_bar_half,
                    material=physical_material,
                    density=100.0,
                )
                builder.add_box_visual(
                    pose=sapien.Pose(handle_center, [1, 0, 0, 0]),
                    half_size=main_bar_half,
                    material=_mat(list(rgba)),
                )
                for bar_side in (-1.0, 1.0):
                    side_pos = np.array(
                        [
                            bar_side * handle_width / 2,
                            handle_side * (body_half[1] + handle_length / 2),
                            handle_z,
                        ]
                    )
                    builder.add_box_collision(
                        pose=sapien.Pose(side_pos, [1, 0, 0, 0]),
                        half_size=side_bar_half,
                        material=physical_material,
                        density=100.0,
                    )
                    builder.add_box_visual(
                        pose=sapien.Pose(side_pos, [1, 0, 0, 0]),
                        half_size=side_bar_half,
                        material=_mat(list(rgba)),
                    )

        actor = builder.build(name=name)
        if pose is not None:
            actor.set_pose(pose)

        super().__init__(actor, name)
        self._body_half = body_half
        self._handle_length = handle_length
        self._handle_width = handle_width
        self.root_body = name
        self.bottom_offset = np.array([0, 0, -body_half[2]])
        self.top_offset = np.array([0, 0, body_half[2]])
        self.horizontal_radius = np.sqrt(2) * (
            max(body_half[0], body_half[1]) + handle_length
        )
        self.important_sites = {"center": "center", "handle0": "h0", "handle1": "h1"}

    @property
    def handle_distance(self) -> float:
        """Distance between the two handles (for bimanual grasp)."""
        return self._body_half[1] * 2 + self._handle_length * 2
