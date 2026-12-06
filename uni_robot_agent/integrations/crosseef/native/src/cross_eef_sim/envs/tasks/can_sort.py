"""Bimanual can sort task - sort red and blue cans into respective bins."""

import numpy as np

from cross_eef_sim.dataset.privileged_info import pack_rigid_object
from cross_eef_sim.envs.base import BimanualBaseEnv
from cross_eef_sim.envs.arenas import TableArena, WallArena, FloorArena
from cross_eef_sim.objects.composite import Bin
from cross_eef_sim.objects.primitives import CylinderObject
from cross_eef_sim.utils.placement import (
    SequentialCompositeSampler,
    UniformRandomSampler,
)
from cross_eef_sim.registry import register_environment


class BimanualCanSortDual(BimanualBaseEnv):
    """Sort red can into red box, blue can into blue box."""

    def __init__(
        self,
        table_full_size: tuple[float, float, float] = (1.2, 1.2, 0.05),
        table_friction: tuple[float, float, float] = (1.0, 0.8, 0.0),
        table_offset: tuple[float, float, float] = (0.0, 0.0, 0.9),
        can_height: float = 0.18,
        can_linear_damping: float = 0.9,
        can_angular_damping: float = 10.0,
        can_max_linear_velocity: float = 1.0,
        can_max_angular_velocity: float = 2.0,
        can_density: float = 500.0,
        red_box_x_range: tuple[float, float] = (0.06, 0.06),
        red_box_y_range: tuple[float, float] = (-0.11, -0.11),
        blue_box_x_range: tuple[float, float] = (0.06, 0.06),
        blue_box_y_range: tuple[float, float] = (0.11, 0.11),
        red_can_x_range: tuple[float, float] = (-0.15, -0.13),
        red_can_y_range: tuple[float, float] = (0.28, 0.32),
        blue_can_x_range: tuple[float, float] = (-0.15, -0.13),
        blue_can_y_range: tuple[float, float] = (-0.32, -0.28),
        can_rotation_range: tuple[float, float] = (0.0, 0.0),
        **kwargs,
    ):
        self.table_full_size = np.array(table_full_size)
        self.table_friction = table_friction
        self.table_offset = np.array(table_offset)
        self.can_height = can_height
        self.can_linear_damping = float(can_linear_damping)
        self.can_angular_damping = float(can_angular_damping)
        self.can_max_linear_velocity = float(can_max_linear_velocity)
        self.can_max_angular_velocity = float(can_max_angular_velocity)
        self.can_density = float(can_density)
        self.red_box_x_range = tuple(red_box_x_range)
        self.red_box_y_range = tuple(red_box_y_range)
        self.blue_box_x_range = tuple(blue_box_x_range)
        self.blue_box_y_range = tuple(blue_box_y_range)
        self.red_can_x_range = tuple(red_can_x_range)
        self.red_can_y_range = tuple(red_can_y_range)
        self.blue_can_x_range = tuple(blue_can_x_range)
        self.blue_can_y_range = tuple(blue_can_y_range)
        self.can_rotation_range = tuple(can_rotation_range)
        super().__init__(**kwargs)

    def _stabilize_dynamic_object(self, obj) -> None:
        """Add damping and speed caps so light touches do not immediately topple cans."""
        actor = getattr(obj, "actor", None)
        if actor is None or not hasattr(actor, "components"):
            return
        for comp in actor.components:
            if not hasattr(comp, "set_linear_damping"):
                continue
            comp.set_linear_damping(self.can_linear_damping)
            comp.set_angular_damping(self.can_angular_damping)
            comp.set_max_linear_velocity(self.can_max_linear_velocity)
            comp.set_max_angular_velocity(self.can_max_angular_velocity)

    def _load_model(self) -> None:
        arena = TableArena(
            self.scene,
            table_full_size=tuple(self.table_full_size),
            table_friction=self.table_friction,
            table_offset=tuple(self.table_offset),
        )
        arena.build()
        wall_arena = WallArena(
            self.scene,
            table_offset=tuple(self.table_offset),
            table_full_size=tuple(self.table_full_size),
        )
        wall_arena.build()
        floor_arena = FloorArena(self.scene)
        floor_arena.build()

        self.red_box = Bin(
            self.scene,
            name="red_box",
            bin_size=(0.25, 0.2, 0.05),
            wall_thickness=0.01,
            transparent_walls=False,
            density=1000,
            rgba=(0.58, 0.15, 0.10, 1.0),
            kinematic=True,
        )
        self.blue_box = Bin(
            self.scene,
            name="blue_box",
            bin_size=(0.25, 0.2, 0.05),
            wall_thickness=0.01,
            transparent_walls=False,
            density=1000,
            rgba=(0.53, 0.77, 0.95, 1.0),
            kinematic=True,
        )
        # High-friction can material for stable two-finger gripper pickup.
        can_friction = (3.0, 2.2, 0.0)
        self.red_can = CylinderObject(
            self.scene,
            name="red_can",
            radius=0.025,
            height=self.can_height,
            rgba=(0.58, 0.15, 0.10, 1.0),
            density=self.can_density,
            friction=can_friction,
        )
        self.blue_can = CylinderObject(
            self.scene,
            name="blue_can",
            radius=0.025,
            height=self.can_height,
            rgba=(0.53, 0.77, 0.95, 1.0),
            density=self.can_density,
            friction=can_friction,
        )
        self._stabilize_dynamic_object(self.red_can)
        self._stabilize_dynamic_object(self.blue_can)
        self._get_placement_initializer()

    def get_privileged_info(self) -> dict:
        return {
            "objects": {
                "red_box": pack_rigid_object(self.red_box),
                "blue_box": pack_rigid_object(self.blue_box),
                "red_can": pack_rigid_object(self.red_can),
                "blue_can": pack_rigid_object(self.blue_can),
            },
            "extras": {},
        }

    def _get_robot_table_top_z(self) -> float:
        return float(self.table_offset[2] + self.table_full_size[2])

    def _get_placement_initializer(self) -> None:
        self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")
        ref = np.array(
            [
                self.table_offset[0],
                self.table_offset[1],
                self.table_offset[2] + self.table_full_size[2],
            ]
        )
        # Bin: bottom at -0.02 from origin (base_pos), so z_offset=0.02 for table contact
        box_z = 0.02
        can_z = self.can_height / 2
        self.placement_initializer.append_sampler(
            UniformRandomSampler(
                name="RedBoxSampler",
                obj=self.red_box,
                x_range=self.red_box_x_range,
                y_range=self.red_box_y_range,
                reference_pos=ref,
                z_offset=box_z,
            )
        )
        self.placement_initializer.append_sampler(
            UniformRandomSampler(
                name="BlueBoxSampler",
                obj=self.blue_box,
                x_range=self.blue_box_x_range,
                y_range=self.blue_box_y_range,
                reference_pos=ref,
                z_offset=box_z,
            )
        )
        self.placement_initializer.append_sampler(
            UniformRandomSampler(
                name="RedCanSampler",
                obj=self.red_can,
                x_range=self.red_can_x_range,
                y_range=self.red_can_y_range,
                rotation=self.can_rotation_range,
                reference_pos=ref,
                z_offset=can_z,
            )
        )
        self.placement_initializer.append_sampler(
            UniformRandomSampler(
                name="BlueCanSampler",
                obj=self.blue_can,
                x_range=self.blue_can_x_range,
                y_range=self.blue_can_y_range,
                rotation=self.can_rotation_range,
                reference_pos=ref,
                z_offset=can_z,
            )
        )

    def _setup_references(self) -> None:
        pass

    def _point_in_bin(self, point: np.ndarray, bin_obj: Bin) -> bool:
        pose = bin_obj.get_pose()
        pos = pose.p
        half = bin_obj.bin_size / 2
        wt = bin_obj.wall_thickness
        local = point - pos
        max_z = self.can_height / 2
        return (
            -half[0] + wt < local[0] < half[0] - wt
            and -half[1] + wt < local[1] < half[1] - wt
            and -half[2] + wt < local[2] < max_z
        )

    def _check_success(self) -> bool:
        red_in_red = self._point_in_bin(self.red_can.get_pose().p, self.red_box)
        blue_in_blue = self._point_in_bin(self.blue_can.get_pose().p, self.blue_box)
        return bool(red_in_red and blue_in_blue)

    def reward(self, action: np.ndarray | None = None) -> float:
        reward = 0.0
        if self._check_success():
            reward = 1.0
        reward *= self.reward_scale
        return float(reward)


register_environment(BimanualCanSortDual)
