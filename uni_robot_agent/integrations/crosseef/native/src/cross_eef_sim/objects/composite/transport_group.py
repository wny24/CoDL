"""Transport group - payload, bins for transport task."""

import numpy as np

from cross_eef_sim.objects.composite.bin import Bin


class TransportGroup:
    """
    Group of objects for transport task: start_bin, payload, target_bin.
    One bin per table, no lid, no trash. Success: payload in target_bin.
    """

    def __init__(
        self,
        scene,
        name: str,
        payload,
        bin_size: tuple[float, float, float] = (0.3, 0.3, 0.15),
        bin_friction: tuple[float, float, float] = (4.0, 3.0, 0.0),
        kinematic_bins: bool = True,
    ):
        self.scene = scene
        self.name = name
        self.payload = payload
        self.bin_size = np.array(bin_size)

        start_bin = Bin(
            scene,
            "start_bin",
            bin_size=tuple(bin_size),
            transparent_walls=False,
            friction=bin_friction,
            density=100000,
            use_texture=True,
            texture_name="WoodDark",
            kinematic=kinematic_bins,
        )
        target_bin = Bin(
            scene,
            "target_bin",
            bin_size=tuple(bin_size),
            transparent_walls=False,
            friction=bin_friction,
            density=100000,
            use_texture=True,
            texture_name="WoodDark",
            kinematic=kinematic_bins,
        )

        self.objects = {
            "start_bin": start_bin,
            "payload": payload,
            "target_bin": target_bin,
        }

    def _point_in_bin(self, point: np.ndarray, bin_obj: Bin) -> bool:
        """Check if point (x,y,z) is inside bin (xy within walls, z above base)."""
        pose = bin_obj.get_pose()
        pos = pose.p
        half = bin_obj.bin_size / 2
        wt = bin_obj.wall_thickness
        local = point - pos
        in_x = -half[0] + wt < local[0] < half[0] - wt
        in_y = -half[1] + wt < local[1] < half[1] - wt
        in_z = local[2] > -half[2] + wt
        return in_x and in_y and in_z

    @property
    def payload_in_target_bin(self) -> bool:
        target_bin = self.objects["target_bin"]
        payload_pos = self.payload.get_pose().p
        return self._point_in_bin(payload_pos, target_bin)
