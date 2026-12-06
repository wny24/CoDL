"""
Base definitions for robot agents in SAPIEN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class Side(Enum):
    """Left or right arm in bimanual setup."""

    LEFT = 0
    RIGHT = 1


@dataclass
class AssemblySpec:
    """
    Specification for an arm+end-effector assembly.

    Attributes:
        id: Assembly identifier (e.g. "xarm7_ability").
        urdf_left: Path to left-hand URDF (or shared URDF for symmetric).
        urdf_right: Path to right-hand URDF (same as urdf_left if symmetric).
        is_symmetric: If True, same URDF for both sides; only pose may differ.
        arm_dof: Number of arm joints (joints 0..arm_dof-1).
        default_qpos_left: Default joint angles for left arm (arm joints only; hand=0).
        default_qpos_right: Default joint angles for right arm.
        drive_stiffness: PD stiffness for position hold.
        drive_damping: PD damping for position hold.
    """

    id: str
    urdf_left: Path
    urdf_right: Path
    is_symmetric: bool = False
    arm_dof: int = 7
    default_qpos_left: list[float] = field(default_factory=list)
    default_qpos_right: list[float] = field(default_factory=list)
    drive_stiffness: float = 1200.0
    drive_damping: float = 50.0
    drive_force_limit: float = 500.0
    arm_stiffness: float | None = None
    """Override stiffness for arm joints (reduces overshoot if lower than drive_stiffness)."""
    arm_damping: float | None = None
    """Override damping for arm joints (higher = less overshoot, may slow settling)."""
    arm_friction: float | None = None
    """Joint friction for non-wrist arm joints."""
    wrist_stiffness: float | None = None
    """Override stiffness for last N wrist joints (resist object weight torque)."""
    wrist_damping: float | None = None
    """Override damping for last N wrist joints."""
    wrist_force_limit: float | None = None
    """Override force limit for wrist joints (resist object weight torque when holding)."""
    wrist_friction: float | None = None
    """Joint friction for wrist joints (passive resistance to rotation when holding)."""
    wrist_joints: int = 2
    """Number of arm joints at the end to use wrist_stiffness/wrist_damping (default: 2)."""
    wrist_drive_physx_mode: str | None = None
    """If ``'acceleration'``, last ``wrist_joints`` arm joints use PhysX drive mode from
    SAPIEN PID docs (often stabler under varying end-effector inertia). None: all ``'force'``."""

    hand_stiffness: float | None = None
    hand_damping: float | None = None
    hand_force_limit: float | None = 25.0
    hand_friction: float | None = None
    """Joint friction for controlled hand / gripper joints."""
    exclude_joints: list[str] = field(default_factory=list)
    """Joint names to exclude from control (e.g. mimic joints that follow a primary)."""
    mimic_map: dict[str, tuple[str, float, float]] = field(default_factory=dict)
    """Mimic joint mapping: {mimic_joint_name: (primary_joint_name, multiplier, offset)}.
    Used in Viewer to keep mimic joints synced when user drags sliders."""
    gripper_flip: bool = False
    """If True, flip gripper joint: target = lo+hi-action so larger action = more open (unified with panda)."""
    gripper_kinematic: bool = False
    """If True, directly set gripper qpos each step (PD drive doesn't work for some prismatic joints)."""
    gripper_mimic_kinematic_only: bool = False
    """If True, keep the primary gripper joint physically driven and only sync mimic joints kinematically."""
    gripper_mimic_drive: bool = False
    """If True, drive mimic gripper joints with PD targets instead of kinematic qpos sync."""
    kinematic_update_qvel: bool = True
    """If True, write qvel after kinematic qpos updates."""
    pd_interpolate: bool = True
    """If True, PD controller interpolates target linearly within each control step (helps hand tracking)."""

    def urdf_for_side(self, side: Side) -> Path:
        return self.urdf_left if side == Side.LEFT else self.urdf_right

    def default_qpos_for_side(self, side: Side) -> list[float]:
        return self.default_qpos_left if side == Side.LEFT else self.default_qpos_right
