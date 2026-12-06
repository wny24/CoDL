"""Bimanual lift tray task - lift pot with two handles."""

import numpy as np

from cross_eef_sim.dataset.privileged_info import pack_rigid_object
from cross_eef_sim.envs.base import BimanualBaseEnv
from cross_eef_sim.envs.arenas import TableArena, WallArena, FloorArena
from cross_eef_sim.objects.composite.pot_with_handles import PotWithHandlesObject
from cross_eef_sim.utils.placement import (
    SequentialCompositeSampler,
    UniformRandomSampler,
)
from cross_eef_sim.registry import register_environment


class BimanualLiftTray(BimanualBaseEnv):
    """Lift tray (pot with handles) above table."""

    def __init__(
        self,
        table_full_size: tuple[float, float, float] = (1.2, 1.2, 0.05),
        table_friction: tuple[float, float, float] = (1.0, 0.8, 0.0),
        table_offset: tuple[float, float, float] = (0.0, 0.0, 0.8),
        **kwargs,
    ):
        self.table_full_size = np.array(table_full_size)
        self.table_friction = table_friction
        self.table_offset = np.array(table_offset)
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

        # 1:1 robosuite TwoArmLift: body (0.07,0.07,0.07) or tray (0.16,0.20,0.05)
        self.pot = PotWithHandlesObject(
            self.scene,
            name="pot",
            body_half_size=(0.20, 0.25, 0.05),
            handle_radius=0.01,
            handle_length=0.06,
            handle_width=0.175,
        )
        self._get_placement_initializer()

    def get_privileged_info(self) -> dict:
        return {
            "objects": {"pot": pack_rigid_object(self.pot)},
            "extras": {},
        }

    def _get_robot_table_top_z(self) -> float:
        return float(self.table_offset[2] + self.table_full_size[2])

    def _get_placement_initializer(self) -> None:
        self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")
        # build_table: table top surface at offset[2] + full_size[2]
        table_top_z = self.table_offset[2] + self.table_full_size[2]
        ref = np.array([self.table_offset[0], self.table_offset[1], table_top_z])
        pot_half_h = self.pot._body_half[2]
        self.placement_initializer.append_sampler(
            UniformRandomSampler(
                name="TraySampler",
                obj=self.pot,
                x_range=(-0.15, -0.05),
                y_range=(-0.03, 0.03),
                rotation=(np.pi - np.pi / 16, np.pi + np.pi / 16),
                reference_pos=ref,
                z_offset=pot_half_h,
            )
        )

    def _setup_references(self) -> None:
        pass

    def _check_success(self) -> bool:
        pot_pos = self.pot.get_pose().p
        table_top = self.table_offset[2] + self.table_full_size[2]
        pot_bottom = pot_pos[2] - self.pot._body_half[2]
        return bool(pot_bottom > table_top + 0.05)

    def reward(self, action: np.ndarray | None = None) -> float:
        reward = 0.0
        if self._check_success():
            reward = 3.0
        reward *= self.reward_scale / 3.0
        return float(reward)


register_environment(BimanualLiftTray)
