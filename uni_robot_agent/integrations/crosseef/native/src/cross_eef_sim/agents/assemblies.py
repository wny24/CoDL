"""
Assembly registry: URDF paths and default poses for each robot type.

Each registered assembly has explicit left/right distinction:
- Asymmetric (dexterous hands): left_hand.urdf, right_hand.urdf
- Symmetric (grippers): same URDF for both; default pose may mirror joint1
"""

from __future__ import annotations

import math
from pathlib import Path

from cross_eef_sim.agents.base import AssemblySpec
from cross_eef_sim.utils.assets import get_assets_dir

ROBOTS_DIR = "robots"

ARM_EXTENDED_J1J7 = [math.pi, 0.13, 0.03, 0.24, 3.14, 1.46, 0.00]

J1_LEFT = math.pi
J1_RIGHT = -math.pi


def _robots_path() -> Path:
    return get_assets_dir() / ROBOTS_DIR


def _make_assembly(
    name: str,
    left_urdf: str,
    right_urdf: str | None = None,
    is_symmetric: bool = False,
    arm_dof: int = 7,
    arm_pose_j2j7: list[float] | None = None,
    drive_force_limit: float = 300.0,
    arm_stiffness: float | None = None,
    arm_damping: float | None = None,
    arm_friction: float | None = None,
    hand_stiffness: float | None = None,
    hand_damping: float | None = None,
    hand_force_limit: float | None = 25.0,
    hand_friction: float | None = None,
    exclude_joints: list[str] | None = None,
    mimic_map: dict[str, tuple[str, float, float]] | None = None,
    wrist_stiffness: float | None = None,
    wrist_damping: float | None = None,
    wrist_force_limit: float | None = None,
    wrist_friction: float | None = None,
    wrist_drive_physx_mode: str | None = None,
    gripper_flip: bool = False,
    gripper_kinematic: bool = False,
    gripper_mimic_kinematic_only: bool = False,
    gripper_mimic_drive: bool = False,
) -> AssemblySpec:
    """Build AssemblySpec with xarm7-style default poses.

    Args:
        arm_pose_j2j7: Joints 2-7 default, or 7D (J1-J7) with J1 overridden per-side. If None, uses ARM_EXTENDED_J1J7.
        hand_stiffness: Optional lower stiffness for hand joints (dexterous hands).
        hand_damping: Optional lower damping for hand joints.
    """
    base = _robots_path() / name
    urdf_l = base / left_urdf
    urdf_r = base / (right_urdf or left_urdf)
    j1j7 = arm_pose_j2j7 if arm_pose_j2j7 is not None else ARM_EXTENDED_J1J7
    # 7D: use J2-J7 from pose, override J1 per-side; 6D: prepend J1 per-side
    j2j7 = j1j7[1:] if len(j1j7) == 7 else j1j7
    q_left = [J1_LEFT] + j2j7
    q_right = [J1_RIGHT] + j2j7
    kwargs: dict = {
        "id": name,
        "urdf_left": urdf_l,
        "urdf_right": urdf_r,
        "is_symmetric": is_symmetric,
        "arm_dof": arm_dof,
        "default_qpos_left": q_left,
        "default_qpos_right": q_right,
        "drive_force_limit": drive_force_limit,
    }
    if arm_stiffness is not None:
        kwargs["arm_stiffness"] = arm_stiffness
    if arm_damping is not None:
        kwargs["arm_damping"] = arm_damping
    if arm_friction is not None:
        kwargs["arm_friction"] = arm_friction
    if hand_stiffness is not None:
        kwargs["hand_stiffness"] = hand_stiffness
    if hand_damping is not None:
        kwargs["hand_damping"] = hand_damping
    if hand_force_limit is not None:
        kwargs["hand_force_limit"] = hand_force_limit
    if hand_friction is not None:
        kwargs["hand_friction"] = hand_friction
    if exclude_joints is not None:
        kwargs["exclude_joints"] = exclude_joints
    if mimic_map is not None:
        kwargs["mimic_map"] = mimic_map
    if wrist_stiffness is not None:
        kwargs["wrist_stiffness"] = wrist_stiffness
    if wrist_damping is not None:
        kwargs["wrist_damping"] = wrist_damping
    if wrist_force_limit is not None:
        kwargs["wrist_force_limit"] = wrist_force_limit
    if wrist_friction is not None:
        kwargs["wrist_friction"] = wrist_friction
    if wrist_drive_physx_mode is not None:
        kwargs["wrist_drive_physx_mode"] = wrist_drive_physx_mode
    if gripper_flip:
        kwargs["gripper_flip"] = True
    if gripper_kinematic:
        kwargs["gripper_kinematic"] = True
    if gripper_mimic_kinematic_only:
        kwargs["gripper_mimic_kinematic_only"] = True
    if gripper_mimic_drive:
        kwargs["gripper_mimic_drive"] = True
    return AssemblySpec(**kwargs)


def _register_assemblies() -> dict[str, AssemblySpec]:
    """Build registry of all assemblies. Left/right explicit per type."""
    reg: dict[str, AssemblySpec] = {}

    # Asymmetric: name, left, right, arm_pose, hand_k, hand_d, hand_force, drive_fl, arm_k, arm_d (optional)
    asymmetric = [
        (
            "xarm7_xhand",
            "xarm7_xhand_left_hand.urdf",
            "xarm7_xhand_right_hand.urdf",
            None,
            None,
            None,
            15.0,
            None,
            None,
            None,
        ),
        (
            "xarm7_xhand1pro",
            "xarm7_xhand1pro_left_hand.urdf",
            "xarm7_xhand1pro_right_hand.urdf",
            None,
            None,
            None,
            15.0,
            None,
            None,
            None,
        ),
        # xarm7_ability: exclude mimic; wrist K/D higher to resist object weight torque.
        (
            "xarm7_ability",
            "xarm7_ability_left_hand.urdf",
            "xarm7_ability_right_hand.urdf",
            None,
            250.0,  # hand_stiffness
            15.0,  # hand_damping
            5.0,  # hand_force_limit
            740.0,  # drive_force_limit
            4400.0,  # arm_stiffness
            115.0,  # arm_damping
            ["index_q2", "middle_q2", "ring_q2", "pinky_q2"],
            {
                "index_q2": ("index_q1", 1.05851325, 0.72349796),
                "middle_q2": ("middle_q1", 1.05851325, 0.72349796),
                "ring_q2": ("ring_q1", 1.05851325, 0.72349796),
                "pinky_q2": ("pinky_q1", 1.05851325, 0.72349796),
            },
            5800.0,  # wrist_stiffness
            350.0,  # 285.0,    # wrist_damping
            120.0,  # wrist_force_limit
            1.6,  # wrist_friction
            "force",  # wrist_drive_physx_mode: PhysX drive mode (SAPIEN PID docs)
        ),
        (
            "xarm7_unitree",
            "xarm7_unitree_dex3_left.urdf",
            "xarm7_unitree_dex3_right.urdf",
            None,
            None,
            None,
            15.0,
            None,
            None,
            None,
        ),
        (
            "xarm7_inspire",
            "xarm7_inspire_left_hand.urdf",
            "xarm7_inspire_right_hand.urdf",
            None,
            None,
            None,
            15.0,
            None,
            None,
            None,
            [
                "thumb_intermediate_joint",
                "thumb_distal_joint",
                "index_intermediate_joint",
                "middle_intermediate_joint",
                "ring_intermediate_joint",
                "pinky_intermediate_joint",
            ],
            {
                "thumb_intermediate_joint": ("thumb_proximal_pitch_joint", 1.334, 0.0),
                "thumb_distal_joint": ("thumb_proximal_pitch_joint", 0.667, 0.0),
                "index_intermediate_joint": ("index_proximal_joint", 1.06399, -0.04545),
                "middle_intermediate_joint": ("middle_proximal_joint", 1.06399, -0.04545),
                "ring_intermediate_joint": ("ring_proximal_joint", 1.06399, -0.04545),
                "pinky_intermediate_joint": ("pinky_proximal_joint", 1.06399, -0.04545),
            },
        ),
    ]
    for item in asymmetric:
        name, left, right = item[0], item[1], item[2]
        arm_pose = item[3] if len(item) > 3 else None
        hand_k = item[4] if len(item) > 4 else None
        hand_d = item[5] if len(item) > 5 else None
        hand_f = item[6] if len(item) > 6 else 25.0
        drive_fl = item[7] if len(item) > 7 else None
        arm_k = item[8] if len(item) > 8 else None
        arm_d = item[9] if len(item) > 9 else None
        exclude = item[10] if len(item) > 10 else None
        mimic = item[11] if len(item) > 11 else None
        wrist_k = item[12] if len(item) > 12 else None
        wrist_d = item[13] if len(item) > 13 else None
        wrist_fl = item[14] if len(item) > 14 else None
        wrist_friction = item[15] if len(item) > 15 else None
        wrist_drive_mode = item[16] if len(item) > 16 else None
        kw = dict(
            arm_pose_j2j7=arm_pose,
            hand_stiffness=hand_k,
            hand_damping=hand_d,
            hand_force_limit=hand_f,
        )
        if exclude is not None:
            kw["exclude_joints"] = exclude
        if mimic is not None:
            kw["mimic_map"] = mimic
        if wrist_k is not None:
            kw["wrist_stiffness"] = float(wrist_k)
        if wrist_d is not None:
            kw["wrist_damping"] = float(wrist_d)
        if wrist_fl is not None:
            kw["wrist_force_limit"] = float(wrist_fl)
        if wrist_friction is not None:
            kw["wrist_friction"] = float(wrist_friction)
        if wrist_drive_mode is not None:
            kw["wrist_drive_physx_mode"] = str(wrist_drive_mode)
        if drive_fl is not None:
            kw["drive_force_limit"] = float(drive_fl)
        if arm_k is not None:
            kw["arm_stiffness"] = float(arm_k)
        if arm_d is not None:
            kw["arm_damping"] = float(arm_d)
        spec = _make_assembly(name, left, right, is_symmetric=False, **kw)
        if spec.urdf_left.exists() and spec.urdf_right.exists():
            reg[name] = spec

    # Symmetric: same URDF for left and right; pose still mirrored via joint1
    # Grippers: exclude mimic joints so gripper = single DOF (left/primary controls, right follows)
    # mimic_map: for Viewer - keep mimic joints synced when user drags sliders
    symmetric = [
        (
            "xarm7_g2_gripper",
            "xarm7_with_gripper.urdf",
            900.0,
            90.0,
            80.0,
            [
                "left_inner_knuckle_joint",
                "right_outer_knuckle_joint",
                "right_inner_knuckle_joint",
                "left_finger_joint",
                "right_finger_joint",
            ],
            {
                "left_inner_knuckle_joint": ("drive_joint", 1.0, 0.0),
                "right_outer_knuckle_joint": ("drive_joint", 1.0, 0.0),
                "right_inner_knuckle_joint": ("drive_joint", 1.0, 0.0),
                "left_finger_joint": ("drive_joint", 1.0, 0.0),
                "right_finger_joint": ("drive_joint", 1.0, 0.0),
            },
            True,  # gripper_flip: external action high=open, URDF joint high=closed
            True,  # gripper_kinematic (keeps SAPIEN mimic joints synchronized)
            True,  # gripper_mimic_kinematic_only (primary joint remains force driven)
        ),
        (
            "xarm7_screwdriver",
            "xarm7_screwdriver.urdf",
            None,
            None,
            None,
            [],
            {},
            False,
            False,
        ),
        (
            "xarm7_panda_gripper",
            "xarm7_panda_gripper.urdf",
            None,
            None,
            40.0,
            ["panda_finger_joint2"],
            {"panda_finger_joint2": ("panda_finger_joint1", 1.0, 0.0)},
            False,  # gripper_flip
            False,  # gripper_kinematic
        ),
        (
            "xarm7_stick",
            "xarm7_stick.urdf",
            None,
            None,
            None,
            [],
            {},
            False,
            False,
        ),
    ]
    for item in symmetric:
        name, urdf = item[0], item[1]
        hand_k = item[2] if len(item) > 2 else None
        hand_d = item[3] if len(item) > 3 else None
        hand_f = item[4] if len(item) > 4 else 25.0
        exclude = item[5] if len(item) > 5 else None
        mimic = item[6] if len(item) > 6 else None
        flip = item[7] if len(item) > 7 else False
        kinematic = item[8] if len(item) > 8 else False
        mimic_only = item[9] if len(item) > 9 else False
        spec = _make_assembly(
            name,
            urdf,
            urdf,
            is_symmetric=True,
            hand_stiffness=hand_k,
            hand_damping=hand_d,
            hand_force_limit=hand_f,
            exclude_joints=exclude,
            mimic_map=mimic,
            gripper_flip=flip,
            gripper_kinematic=kinematic,
            gripper_mimic_kinematic_only=mimic_only,
        )
        if name == "xarm7_g2_gripper":
            # Keep the gripper contact compliant, but leave the xArm responsive
            # enough for teleop. The previous all-soft UF-style arm settings
            # made the wrist and arm visibly lag behind the operator.
            spec.arm_stiffness = 2600.0
            spec.arm_damping = 130.0
            spec.arm_friction = 0.8
            spec.drive_force_limit = 320.0
            spec.hand_stiffness = 180.0
            spec.hand_damping = 45.0
            spec.hand_force_limit = 24.0
            spec.hand_friction = 0.5
            spec.wrist_stiffness = 4500.0
            spec.wrist_damping = 120.0
            spec.wrist_force_limit = 280.0
            spec.wrist_friction = 0.8
            spec.wrist_drive_physx_mode = "force"
            spec.gripper_kinematic = True
            spec.gripper_mimic_kinematic_only = True
            spec.gripper_mimic_drive = False
            spec.kinematic_update_qvel = False
        if spec.urdf_left.exists():
            reg[name] = spec

    return reg


ASSEMBLY_REGISTRY = _register_assemblies()


def get_assembly(assembly_id: str) -> AssemblySpec | None:
    """Get assembly spec by id."""
    return ASSEMBLY_REGISTRY.get(assembly_id)


def list_assemblies() -> list[str]:
    """List available assembly ids."""
    return sorted(ASSEMBLY_REGISTRY.keys())
