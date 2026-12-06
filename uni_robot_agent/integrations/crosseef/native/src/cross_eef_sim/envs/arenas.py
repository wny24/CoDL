"""Basic arena definitions for manipulation tasks."""

from __future__ import annotations

import numpy as np
import sapien
from transforms3d.quaternions import axangle2quat

from cross_eef_sim.utils.assets import (
    create_material_with_texture,
    build_tiled_box_mesh,
)


class TableArena:
    """Single-table arena with optional legs and texture."""

    def __init__(
        self,
        scene: sapien.Scene,
        table_full_size: tuple[float, float, float] = (1.2, 1.8, 0.05),
        table_friction: tuple[float, float, float] = (1.0, 0.8, 0.0),
        table_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        has_legs: bool = True,
        texture_name: str = "Ceramic",
    ):
        self.scene = scene
        self.table_full_size = np.array(table_full_size)
        self.table_friction = table_friction
        self.table_offset = np.array(table_offset)
        self.has_legs = has_legs
        self.texture_name = texture_name
        self.table = None

    def build(self):
        """Build and add table to scene."""
        self.table = build_table(
            self.scene,
            tuple(self.table_full_size),
            self.table_offset,
            self.table_friction,
            name="table",
            has_legs=self.has_legs,
            texture_name=self.texture_name,
        )
        return self.table


class MultiTableArena:
    """Dual-table arena for transport task. 1:1 BiXEmbodiment: has_legs=True."""

    def __init__(
        self,
        scene: sapien.Scene,
        table_offsets: np.ndarray,
        table_full_sizes: np.ndarray,
        table_frictions: tuple[float, float, float] = (1.0, 0.8, 0.0),
        has_legs: bool = True,
        texture_name: str = "Ceramic",
    ):
        self.scene = scene
        self.table_offsets = np.asarray(table_offsets)
        self.table_full_sizes = np.asarray(table_full_sizes)
        self.table_frictions = table_frictions
        self.has_legs = has_legs
        self.texture_name = texture_name
        self.tables: list = []

    def build(self):
        """Build and add tables to scene."""
        self.tables = []
        for i, (offset, full_size) in enumerate(
            zip(self.table_offsets, self.table_full_sizes)
        ):
            t = build_table(
                self.scene,
                tuple(full_size),
                offset,
                self.table_frictions,
                name=f"table_{i}",
                has_legs=self.has_legs,
                texture_name=self.texture_name,
            )
            self.tables.append(t)
        return self.tables


class FloorArena:
    """Floor arena for tasks that don't require a table."""

    def __init__(
        self,
        scene: sapien.Scene,
        half_size: tuple[float, float, float] = (5, 5, 0.005),
        tile_size: float = 0.5,
        texture_name: str = "LightGrayFloorTile",
    ):
        self.scene = scene
        self.half_size = half_size
        self.tile_size = tile_size
        self.texture_name = texture_name
        self.floor = None

    def build(self):
        """Build and add floor to scene."""
        self.floor = build_floor(
            self.scene,
            half_size=self.half_size,
            tile_size=self.tile_size,
            texture_name=self.texture_name,
        )
        return self.floor


class WallArena:
    """Three walls behind table forming trapezoidal background."""

    def __init__(
        self,
        scene: sapien.Scene,
        table_offset: tuple[float, float, float] = (0.0, 0.0, 0.7),
        table_full_size: tuple[float, float, float] = (1.2, 1.2, 0.05),
        texture_name: str = "GrayPlaster",
        tile_size: float = 1,
    ):
        self.scene = scene
        self.table_offset = np.array(table_offset)
        self.table_full_size = np.array(table_full_size)
        self.texture_name = texture_name
        self.tile_size = tile_size
        self.walls: list = []

    def build(self):
        """Build three walls behind table in trapezoid layout."""
        self.walls = build_wall_background(
            self.scene,
            table_offset=tuple(self.table_offset),
            table_full_size=tuple(self.table_full_size),
            texture_name=self.texture_name,
            tile_size=self.tile_size,
        )
        return self.walls


# ----------------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------------


def build_table(
    scene: sapien.Scene,
    full_size: tuple[float, float, float],
    offset: np.ndarray | tuple[float, float, float],
    friction: tuple[float, float, float] = (1.0, 0.8, 0.0),
    name: str = "table",
    has_legs: bool = True,
    texture_name: str = "LightTableWood",
):
    """Build a table actor with top and optional legs.

    Args:
        scene: SAPIEN scene
        full_size: (x, y, z) full dimensions of table top
        offset: (x, y, z) position of table center (top surface center)
        friction: (static, dynamic, restitution)
        name: Actor name
        has_legs: If True, add four legs
        texture_name: Texture for table

    Returns:
        Table actor (kinematic)
    """
    half_size = np.array(full_size) / 2
    offset = np.asarray(offset)
    # Actor center at table top center; table top extends ±half_size
    pos = offset + np.array([0, 0, half_size[2]])

    physical_material = scene.create_physical_material(
        static_friction=friction[0],
        dynamic_friction=friction[1],
        restitution=friction[2],
    )

    table_mat, _ = create_material_with_texture(texture_name)
    leg_mat, _ = create_material_with_texture("Metal")

    builder = scene.create_actor_builder()

    # Table top
    builder.add_box_collision(
        half_size=half_size,
        material=physical_material,
    )
    builder.add_box_visual(half_size=half_size, material=table_mat)

    # Legs
    if has_legs:
        leg_half_xy = 0.02
        leg_inset = 0.02
        leg_x = half_size[0] - leg_inset - leg_half_xy
        leg_y = half_size[1] - leg_inset - leg_half_xy
        ground_z = -offset[2] - half_size[2]
        leg_half_h = (offset[2] - 0) / 2
        leg_center_z = ground_z + leg_half_h

        for sx in (1, -1):
            for sy in (1, -1):
                leg_pos = np.array([sx * leg_x, sy * leg_y, leg_center_z])
                leg_half = np.array([leg_half_xy, leg_half_xy, leg_half_h])
                builder.add_box_collision(
                    pose=sapien.Pose(leg_pos, [1, 0, 0, 0]),
                    half_size=leg_half,
                    material=physical_material,
                )
                builder.add_box_visual(
                    pose=sapien.Pose(leg_pos, [1, 0, 0, 0]),
                    half_size=leg_half,
                    material=leg_mat,
                )

    table = builder.build_kinematic(name=name)
    table.set_pose(sapien.Pose(pos, [1, 0, 0, 0]))
    return table


def build_floor(
    scene: sapien.Scene,
    texture_name: str = "LightGrayFloorTile",
    half_size: tuple[float, float, float] = (3, 3, 0.005),
    tile_size: float = 0.5,
):
    """Build a floor actor with tiled texture.

    Args:
        half_size: (x, y, z) half-extents. Default (5,5,0.005) -> 10m x 10m x 1cm floor.
        tile_size: Texture repeat interval in meters (e.g. 0.5 = 50cm tiles).
    """
    full_size = (half_size[0] * 2, half_size[1] * 2, half_size[2] * 2)
    floor_mat, _ = create_material_with_texture(texture_name)
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=half_size)

    mesh_path = build_tiled_box_mesh(*full_size, tile_size=tile_size, cache_key="floor")
    builder.add_visual_from_file(
        str(mesh_path),
        scale=full_size,
        material=floor_mat,
    )

    floor = builder.build_kinematic(name="floor")
    floor.set_pose(sapien.Pose([0, 0, 0], [1, 0, 0, 0]))
    return floor


def build_wall_background(
    scene: sapien.Scene,
    table_offset: tuple[float, float, float] = (0.0, 0.0, 0.7),
    table_full_size: tuple[float, float, float] = (1.2, 1.2, 0.05),
    texture_name: str = "LightTableWood",
    tile_size: float = 0.5,
) -> list:
    """
    Build four walls forming closed trapezoidal room.

    Coordinate convention: x = front-back (depth), y = left-right.
    Back (+x), front (-x), left (-y), right (+y). Trapezoid: narrow at back, wide at front.
    Dimensions ensure table fits inside.
    """
    # Table extent
    _table_half_x = table_full_size[0] / 2
    _table_half_y = table_full_size[1] / 2
    _tcx, tcy = table_offset[0], table_offset[1]

    # Wall dimensions (meters): room-scale trapezoid, ~15% inward for compact room
    wall_height = 3.695
    wall_thickness = 0.04
    back_width = 4.7
    front_width = 5.95
    depth = 4.25
    # Center walls on origin: back and front equidistant from 0
    back_x_inner = depth / 2
    front_x = -depth / 2
    joint_overlap = wall_thickness / 2  # Back wall overlaps side walls to close seams

    # Side wall length must match diagonal from back to front corner
    dy_half = (front_width - back_width) / 2
    side_length = np.sqrt(depth**2 + dy_half**2)

    # Back wall: center at back_x_inner + thickness/2
    back_x = back_x_inner + wall_thickness / 2
    # Back wall extends past side wall joints for seamless overlap
    back_visual_width = back_width + 2 * joint_overlap
    back_half = (wall_thickness / 2, back_visual_width / 2, wall_height / 2)
    back_pos = np.array([back_x, tcy, wall_height / 2])
    full_back = (wall_thickness, back_visual_width, wall_height)

    # Side walls: back corners at (back_x_inner, ±back_width/2), front at (front_x, ±front_width/2)
    back_left_y = -back_width / 2
    back_right_y = back_width / 2
    front_left_y = -front_width / 2
    front_right_y = front_width / 2

    left_center_x = (back_x_inner + front_x) / 2
    left_center_y = (back_left_y + front_left_y) / 2
    right_center_x = left_center_x
    right_center_y = (back_right_y + front_right_y) / 2

    # Rotation: wall local +x = back-to-front direction
    dx = front_x - back_x_inner
    dy_left = front_left_y - back_left_y
    dy_right = front_right_y - back_right_y
    q_left = axangle2quat([0.0, 0.0, 1.0], np.arctan2(dy_left, dx), is_normalized=True)
    q_right = axangle2quat(
        [0.0, 0.0, 1.0], np.arctan2(dy_right, dx), is_normalized=True
    )

    side_half = (side_length / 2, wall_thickness / 2, wall_height / 2)
    full_side = (side_length, wall_thickness, wall_height)

    wall_mat, _ = create_material_with_texture(texture_name)
    walls = []

    # Back wall (double_sided so inner face renders)
    mesh_path = build_tiled_box_mesh(
        *full_back,
        tile_size=tile_size,
        cache_key="wall_back",
        double_sided=True,
    )
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=back_half)
    builder.add_visual_from_file(str(mesh_path), scale=full_back, material=wall_mat)
    back_wall = builder.build_kinematic(name="wall_back")
    back_wall.set_pose(sapien.Pose(back_pos, [1, 0, 0, 0]))
    walls.append(back_wall)

    # Left wall (double_sided so inner face toward +y renders)
    mesh_path = build_tiled_box_mesh(
        *full_side,
        tile_size=tile_size,
        cache_key="wall_side",
        double_sided=True,
    )
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=side_half)
    builder.add_visual_from_file(str(mesh_path), scale=full_side, material=wall_mat)
    left_wall = builder.build_kinematic(name="wall_left")
    left_wall.set_pose(
        sapien.Pose(
            np.array([left_center_x, left_center_y, wall_height / 2]),
            q_left,
        )
    )
    walls.append(left_wall)

    # Right wall
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=side_half)
    builder.add_visual_from_file(str(mesh_path), scale=full_side, material=wall_mat)
    right_wall = builder.build_kinematic(name="wall_right")
    right_wall.set_pose(
        sapien.Pose(
            np.array([right_center_x, right_center_y, wall_height / 2]),
            q_right,
        )
    )
    walls.append(right_wall)

    # Front wall: closes trapezoid, inner face at front_x
    front_visual_width = front_width + 2 * joint_overlap
    front_half = (wall_thickness / 2, front_visual_width / 2, wall_height / 2)
    front_pos = np.array([front_x - wall_thickness / 2, tcy, wall_height / 2])
    full_front = (wall_thickness, front_visual_width, wall_height)
    mesh_path_front = build_tiled_box_mesh(
        *full_front,
        tile_size=tile_size,
        cache_key="wall_front",
        double_sided=True,
    )
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=front_half)
    builder.add_visual_from_file(
        str(mesh_path_front), scale=full_front, material=wall_mat
    )
    front_wall = builder.build_kinematic(name="wall_front")
    front_wall.set_pose(sapien.Pose(front_pos, [1, 0, 0, 0]))
    walls.append(front_wall)

    return walls
