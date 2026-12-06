"""Bimanual transport task - move a can from start bin to target bin."""

import numpy as np
import sapien
from transforms3d.quaternions import quat2mat

from cross_eef_sim.dataset.privileged_info import pack_rigid_object
from cross_eef_sim.envs.base import BimanualBaseEnv
from cross_eef_sim.envs.arenas import MultiTableArena, WallArena, FloorArena
from cross_eef_sim.objects.composite import TransportGroup
from cross_eef_sim.objects.primitives import CylinderObject
from cross_eef_sim.utils.placement import (
    SequentialCompositeSampler,
    UniformRandomSampler,
)
from cross_eef_sim.registry import register_environment


class BimanualTransport(BimanualBaseEnv):
    """Transport a can (same primitive as BimanualCanSortDual) from start bin to target bin."""

    def __init__(
        self,
        tables_boundary: tuple[float, float, float] = (1.0, 1.5, 0.05),
        table_friction: tuple[float, float, float] = (1.0, 0.8, 0.0),
        bin_size: tuple[float, float, float] = (0.22, 0.22, 0.09),
        can_height: float = 0.25,
        can_linear_damping: float = 0.9,
        can_angular_damping: float = 10.0,
        can_max_linear_velocity: float = 1.0,
        can_max_angular_velocity: float = 2.0,
        can_density: float = 500.0,
        **kwargs,
    ):
        self.tables_boundary = np.array(tables_boundary)
        self.table_full_size = self.tables_boundary.copy()
        self.table_full_size[1] *= 0.25
        self.table_friction = table_friction
        self.table_offsets = np.zeros((2, 3))
        self.table_offsets[:, 0] = 0.08  # both tables +x a bit
        # Tables closer: 1/4 instead of 3/8
        self.table_offsets[0, 1] = self.tables_boundary[1] * -1 / 4
        self.table_offsets[1, 1] = self.tables_boundary[1] * 1 / 4
        self.table_offsets[:, 2] = 0.8
        self.bin_size = np.array(bin_size)
        self.can_height = float(can_height)
        self.can_linear_damping = float(can_linear_damping)
        self.can_angular_damping = float(can_angular_damping)
        self.can_max_linear_velocity = float(can_max_linear_velocity)
        self.can_max_angular_velocity = float(can_max_angular_velocity)
        self.can_density = float(can_density)
        super().__init__(**kwargs)

    def _stabilize_dynamic_object(self, obj) -> None:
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
        arena = MultiTableArena(
            self.scene,
            table_offsets=self.table_offsets,
            table_full_sizes=np.tile(self.table_full_size, (2, 1)),
            table_frictions=self.table_friction,
        )
        arena.build()
        # Wall/floor for multi-table: use center and full span
        wall_arena = WallArena(
            self.scene,
            table_offset=(0.0, 0.0, 0.8),
            table_full_size=(1.0, 1.5, 0.05),
        )
        wall_arena.build()
        floor_arena = FloorArena(self.scene)
        floor_arena.build()

        can_friction = (6.0, 4.0, 0.0)
        self.payload = CylinderObject(
            self.scene,
            name="payload",
            radius=0.025,
            height=self.can_height,
            rgba=(0.58, 0.15, 0.10, 1.0),
            density=self.can_density,
            friction=can_friction,
        )
        self._stabilize_dynamic_object(self.payload)
        self.transport = TransportGroup(
            self.scene,
            "transport",
            payload=self.payload,
            bin_size=tuple(self.bin_size),
            kinematic_bins=True,
        )
        self._get_placement_initializer()

    def get_privileged_info(self) -> dict:
        o = self.transport.objects
        return {
            "objects": {
                "start_bin": pack_rigid_object(o["start_bin"]),
                "payload": pack_rigid_object(o["payload"]),
                "target_bin": pack_rigid_object(o["target_bin"]),
            },
            "extras": {},
        }

    def _get_robot_table_top_z(self) -> float:
        return float(self.table_offsets[0, 2] + self.table_full_size[2])

    def _get_placement_initializer(self) -> None:
        self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")
        pos_tol = 0.005
        bin_z = self.bin_size[2] / 2
        can_half_h = self.can_height / 2
        bin_x = -0.2  # same x on both tables
        for obj_name, table_num, x, r, r_tol, z_off in [
            ("start_bin", 0, bin_x, 0, 0, bin_z),
            (
                "payload",
                0,
                bin_x,
                0,
                np.pi / 6,
                can_half_h,
            ),  # override in _reset_internal
            ("target_bin", 1, bin_x, 0, 0, bin_z),
        ]:
            obj = self.transport.objects[obj_name]
            table_pos = self.table_offsets[table_num]
            table_top = table_pos[2] + self.table_full_size[2]
            ref = np.array([table_pos[0], table_pos[1], table_top])
            self.placement_initializer.append_sampler(
                UniformRandomSampler(
                    name=f"{obj_name}ObjectSampler",
                    obj=obj,
                    x_range=[x - pos_tol, x + pos_tol],
                    y_range=[-pos_tol, pos_tol],
                    rotation=[r - r_tol, r + r_tol],
                    reference_pos=ref,
                    z_offset=z_off,
                )
            )

    def _setup_references(self) -> None:
        pass

    def _reset_internal(self) -> None:
        if self.placement_initializer is not None and not self.deterministic_reset:
            placements = self.placement_initializer.sample()
            start_bin_pos = None
            for name, (pos, quat, obj) in placements.items():
                if "start_bin" in name:
                    start_bin_pos = pos
                    break
            sb = self.transport.objects["start_bin"]
            can_half_h = self.can_height / 2
            for name, (pos, quat, obj) in placements.items():
                if "payload" in name and start_bin_pos is not None:
                    # Bin actor origin at outer-volume center (z=0 mid-height). Inner floor =
                    # top of base plate in local frame: -bin_size[2]/2 + 3*wall_thickness/2
                    # (was -bin_size/2 + wall/2, one wall_thickness too low → penetration / launch).
                    h, wt = float(self.bin_size[2]), float(sb.wall_thickness)
                    inner_floor_local_z = -h / 2 + 1.5 * wt
                    bin_floor_z = float(start_bin_pos[2]) + inner_floor_local_z
                    payload_center_z = bin_floor_z + can_half_h
                    pos = np.array(
                        [start_bin_pos[0], start_bin_pos[1], payload_center_z]
                    )
                obj.set_pose(sapien.Pose(np.asarray(pos), np.asarray(quat)))

    def _check_success(self) -> bool:
        pose = self.payload.get_pose()
        center = np.asarray(pose.p, dtype=np.float32)
        local_z_axis = quat2mat(np.asarray(pose.q, dtype=np.float32))[:, 2]
        lower_quarter_point = center - local_z_axis * (self.can_height * 0.25)
        target_bin = self.transport.objects["target_bin"]
        return bool(self.transport._point_in_bin(lower_quarter_point, target_bin))

    def reward(self, action: np.ndarray | None = None) -> float:
        reward = 0.0
        if self._check_success():
            reward = 1.0
        reward *= self.reward_scale
        return float(reward)


register_environment(BimanualTransport)
