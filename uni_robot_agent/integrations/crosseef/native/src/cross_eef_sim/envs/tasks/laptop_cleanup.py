"""Bimanual laptop cleanup - close laptop and place mouse on it.

Laptop (11581) starts open, mouse (103023) beside. Success: laptop closed, mouse on keyboard.
"""

import numpy as np

from cross_eef_sim.dataset.privileged_info import pack_extra_scalar, pack_rigid_object
from cross_eef_sim.envs.base import BimanualBaseEnv
from cross_eef_sim.envs.arenas import TableArena, WallArena, FloorArena
from cross_eef_sim.objects.composite import LaptopObject
from cross_eef_sim.objects.mesh_loader import load_partnet_mouse
from cross_eef_sim.utils.placement import (
    SequentialCompositeSampler,
    UniformRandomSampler,
)
from cross_eef_sim.registry import register_environment


class BimanualLaptopCleanup(BimanualBaseEnv):
    """Close laptop and place mouse on keyboard. Laptop starts open, mouse beside.

    Screen open/close: use initial_screen_qpos (joint qpos ~0.6 open, ~-1.5 closed).
    """

    def __init__(
        self,
        table_full_size: tuple[float, float, float] = (1.2, 1.2, 0.05),
        table_friction: tuple[float, float, float] = (1.0, 0.8, 0.0),
        table_offset: tuple[float, float, float] = (0.0, 0.0, 0.8),
        initial_screen_qpos: float = 0.4,
        laptop_x_range: tuple[float, float] = (-0.02, 0.02),
        laptop_y_range: tuple[float, float] = (-0.12, -0.08),
        laptop_rotation_range: tuple[float, float] = (np.pi, np.pi),
        mouse_x_range: tuple[float, float] = (-0.05, 0.05),
        mouse_y_range: tuple[float, float] = (0.28, 0.30),
        mouse_rotation_range: tuple[float, float] = (0.0, 0.0),
        **kwargs,
    ):
        self.table_full_size = np.array(table_full_size)
        self.table_friction = table_friction
        self.table_offset = np.array(table_offset)
        self.initial_screen_qpos = initial_screen_qpos
        self.laptop_x_range = tuple(laptop_x_range)
        self.laptop_y_range = tuple(laptop_y_range)
        self.laptop_rotation_range = tuple(laptop_rotation_range)
        self.mouse_x_range = tuple(mouse_x_range)
        self.mouse_y_range = tuple(mouse_y_range)
        self.mouse_rotation_range = tuple(mouse_rotation_range)
        super().__init__(**kwargs)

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

        self.laptop = LaptopObject(
            self.scene,
            name="laptop",
            scale=0.35,
        )
        self.mouse = load_partnet_mouse(
            self.scene,
            name="mouse",
            scale=0.09,
            density=200.0,
        )
        self._get_placement_initializer()

    def _get_robot_table_top_z(self) -> float:
        return float(self.table_offset[2] + self.table_full_size[2])

    def _get_placement_initializer(self) -> None:
        self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")
        table_top_z = self.table_offset[2] + self.table_full_size[2]
        ref = np.array([self.table_offset[0], self.table_offset[1], table_top_z])
        # PartNet Y-up: laptop 11581 bbox min_y=-0.254 -> bottom offset 0.254*scale
        # Mouse 103023 base_body: bbox min_y=-0.272 -> bottom offset 0.346*scale (mesh_loader)
        # Sink -0.003 for table contact without visible penetration
        sink = -0.003
        laptop_z = 0.254 * self.laptop._scale + sink
        mouse_z = getattr(self.mouse, "mouse_bottom_offset", 0.346 * 0.09) + sink
        self.placement_initializer.append_sampler(
            UniformRandomSampler(
                name="LaptopSampler",
                obj=self.laptop,
                x_range=self.laptop_x_range,
                y_range=self.laptop_y_range,
                rotation=self.laptop_rotation_range,
                reference_pos=ref,
                z_offset=laptop_z,
            )
        )
        self.placement_initializer.append_sampler(
            UniformRandomSampler(
                name="MouseSampler",
                obj=self.mouse,
                x_range=self.mouse_x_range,
                y_range=self.mouse_y_range,  # +y direction
                rotation=self.mouse_rotation_range,
                reference_pos=ref,
                z_offset=mouse_z,
            )
        )

    def get_privileged_info(self) -> dict:
        return {
            "objects": {
                "laptop": pack_rigid_object(self.laptop),
                "mouse": pack_rigid_object(self.mouse),
            },
            "extras": {
                "laptop_screen_qpos": pack_extra_scalar(self.laptop.get_screen_qpos())
            },
        }

    def _setup_references(self) -> None:
        self.obj_body_id = {"laptop": "laptop", "mouse": "mouse"}

    def _reset_internal(self) -> None:
        super()._reset_internal()
        # Laptop screen: qpos ~0.6 open, ~-1.5 closed (joint limit -1.83..0.68)
        if not self.deterministic_reset:
            self.laptop.set_screen_qpos(self.initial_screen_qpos)

    def _check_success(self) -> bool:
        screen_closed = self.laptop.is_screen_closed(threshold=-0.5)
        mouse_on_laptop = self.laptop.point_on_keyboard_surface(
            np.array(self.mouse.get_pose().p),
            z_tol=0.04,
        )
        return bool(screen_closed and mouse_on_laptop)

    def reward(self, action: np.ndarray | None = None) -> float:
        reward = 0.0
        if self._check_success():
            reward = 1.0
        reward *= self.reward_scale
        return float(reward)


register_environment(BimanualLaptopCleanup)
