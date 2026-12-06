"""
Base agent: single robot with controller.

Adapted from ManiSkill BaseAgent. Simplified for plain SAPIEN, single env.
Uses AssemblySpec for URDF paths; controller built from config.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from cross_eef_sim.agents.controllers import (
    BaseController,
    PDJointPosController,
    PDJointPosControllerConfig,
)
from cross_eef_sim.agents.base import AssemblySpec

if TYPE_CHECKING:
    import sapien


class BaseAgent:
    """
    Single robot agent with controller.

    Loads articulation from URDF, builds controller from config.
    Exposes set_action, before_simulation_step, get_proprioception, etc.
    """

    def __init__(
        self,
        articulation: "sapien.Articulation",
        controller: BaseController,
        control_freq: float,
        name: str = "agent",
    ):
        self.robot = articulation
        self._controller = controller
        self._control_freq = control_freq
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def controller(self) -> BaseController:
        return self._controller

    @property
    def action_space(self):
        return self.controller.action_space

    @property
    def action_dim(self) -> int:
        """Action dimension (for flat action vector)."""
        sp = self.controller.single_action_space
        return int(sp.shape[0])

    @property
    def uses_normalized_actions(self) -> bool:
        return self.controller.uses_normalized_actions

    def get_physical_action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """See :meth:`BaseController.get_physical_action_bounds`."""
        return self.controller.get_physical_action_bounds()

    def policy_action_from_physical(self, physical_action: np.ndarray) -> np.ndarray:
        """See :meth:`BaseController.policy_action_from_physical`."""
        return self.controller.policy_action_from_physical(physical_action)

    def set_action(self, action: np.ndarray) -> None:
        """Set action for next control step."""
        self.controller.set_action(action)

    def before_simulation_step(self) -> None:
        """Call before each simulation step (within a control step)."""
        self.controller.before_simulation_step()

    def get_proprioception(self) -> dict[str, Any]:
        """Get proprioceptive state: qpos, qvel, controller state."""
        obs = {
            "qpos": np.asarray(self.robot.get_qpos(), dtype=np.float32),
            "qvel": np.asarray(self.robot.get_qvel(), dtype=np.float32),
        }
        ctrl_state = self.controller.get_state()
        if ctrl_state:
            obs["controller"] = ctrl_state
        return obs

    def get_state(self) -> dict[str, Any]:
        """Get full state for serialization."""
        root = self.robot.get_links()[0]
        return {
            "robot_root_pose": root.get_pose(),
            "robot_qpos": np.asarray(self.robot.get_qpos()),
            "robot_qvel": np.asarray(self.robot.get_qvel()),
            "controller": self.controller.get_state(),
        }

    def set_state(self, state: dict[str, Any], ignore_controller: bool = False) -> None:
        """Restore state."""
        self.robot.set_root_pose(state["robot_root_pose"])
        self.robot.set_qpos(state["robot_qpos"])
        self.robot.set_qvel(state["robot_qvel"])
        if not ignore_controller and "controller" in state:
            self.controller.set_state(state["controller"])

    def reset(self, init_qpos: np.ndarray | None = None) -> None:
        """Reset to clean state."""
        if init_qpos is not None:
            self.robot.set_qpos(init_qpos)
        qvel = self.robot.get_qvel()
        if qvel is not None:
            self.robot.set_qvel(np.zeros_like(qvel))
        self.controller.reset()


def build_pd_joint_pos_controller(
    articulation: "sapien.Articulation",
    assembly_spec: AssemblySpec,
    control_freq: float,
    sim_freq: float = 1.0 / 240.0,
    full_kinematic: bool = False,
) -> BaseController:
    """
    Build a PD joint position controller from AssemblySpec.

    Uses all active joints with assembly's stiffness/damping, excluding mimic joints
    (exclude_joints). Grippers: single DOF (primary joint only; mimic follows).
    """
    active = articulation.get_active_joints()
    all_names = [j.name for j in active]
    exclude = set(assembly_spec.exclude_joints or [])
    joint_names = [n for n in all_names if n not in exclude]
    n_controlled = len(joint_names)

    # Build stiffness/damping for controlled joints only (index by position in all_names)
    arm_k = (
        assembly_spec.arm_stiffness
        if assembly_spec.arm_stiffness is not None
        else assembly_spec.drive_stiffness
    )
    arm_d = (
        assembly_spec.arm_damping
        if assembly_spec.arm_damping is not None
        else assembly_spec.drive_damping
    )
    k = np.full(n_controlled, arm_k, dtype=np.float64)
    d = np.full(n_controlled, arm_d, dtype=np.float64)
    f = np.full(
        n_controlled,
        float(getattr(assembly_spec, "drive_force_limit", 200.0)),
        dtype=np.float64,
    )
    hand_ctrl_indices: list[int] = []
    wrist_start = assembly_spec.arm_dof - getattr(assembly_spec, "wrist_joints", 2)
    friction = np.zeros(n_controlled, dtype=np.float64)
    arm_friction = getattr(assembly_spec, "arm_friction", None)
    hand_friction = getattr(assembly_spec, "hand_friction", None)
    for i, name in enumerate(joint_names):
        idx_in_all = all_names.index(name)
        if idx_in_all >= assembly_spec.arm_dof:
            hand_ctrl_indices.append(i)
            if assembly_spec.hand_stiffness is not None:
                k[i] = assembly_spec.hand_stiffness
            if assembly_spec.hand_damping is not None:
                d[i] = assembly_spec.hand_damping
            hand_force_limit = getattr(assembly_spec, "hand_force_limit", None)
            if hand_force_limit is not None:
                f[i] = float(hand_force_limit)
            if hand_friction is not None:
                friction[i] = float(hand_friction)
        elif idx_in_all >= wrist_start:
            # Wrist joints: higher K/D/force_limit to resist object weight torque when holding
            if getattr(assembly_spec, "wrist_stiffness", None) is not None:
                k[i] = float(assembly_spec.wrist_stiffness)
            if getattr(assembly_spec, "wrist_damping", None) is not None:
                d[i] = float(assembly_spec.wrist_damping)
            wrist_force_limit = getattr(assembly_spec, "wrist_force_limit", None)
            if wrist_force_limit is not None:
                f[i] = float(wrist_force_limit)
            wrist_friction = getattr(assembly_spec, "wrist_friction", None)
            if wrist_friction is not None:
                friction[i] = float(wrist_friction)
            elif arm_friction is not None:
                friction[i] = float(arm_friction)
        elif arm_friction is not None:
            friction[i] = float(arm_friction)

    kinematic_qvel = np.full(n_controlled, 2.0, dtype=np.float64)
    if len(hand_ctrl_indices) > 0:
        kinematic_qvel[np.asarray(hand_ctrl_indices, dtype=np.int32)] = (
            5.5  # faster finger tracking (kinematic mode)
        )

    gripper_kinematic = getattr(assembly_spec, "gripper_kinematic", False)
    gripper_mimic_drive = getattr(assembly_spec, "gripper_mimic_drive", False)
    # PD interpolate: ramp target linearly within control step (reduces target jump, helps tracking)
    pd_interpolate = (
        not full_kinematic
        and len(hand_ctrl_indices) > 0
        and getattr(assembly_spec, "pd_interpolate", True)
    )
    wrist_physx_mode = getattr(assembly_spec, "wrist_drive_physx_mode", None)
    drive_modes: tuple[str, ...] | None = None
    if wrist_physx_mode in ("force", "acceleration"):
        dm = ["force"] * n_controlled
        for i, name in enumerate(joint_names):
            idx_in_all = all_names.index(name)
            if wrist_start <= idx_in_all < assembly_spec.arm_dof:
                dm[i] = str(wrist_physx_mode)
        drive_modes = tuple(dm)

    mimic_updates: list[tuple[int, int, float, float]] = []
    if (
        (gripper_kinematic or gripper_mimic_drive)
        and assembly_spec.mimic_map
        and len(joint_names) > 0
    ):
        all_names = [j.name for j in active]
        primary_name = joint_names[-1]
        for mimic_name, (prim_name, mult, offset) in assembly_spec.mimic_map.items():
            if prim_name != primary_name or mimic_name not in all_names:
                continue
            mimic_idx = all_names.index(mimic_name)
            prim_ctrl_idx = len(joint_names) - 1
            mimic_updates.append((mimic_idx, prim_ctrl_idx, mult, offset))

    config = PDJointPosControllerConfig(
        joint_names=joint_names,
        lower=None,
        upper=None,
        flip_gripper=getattr(assembly_spec, "gripper_flip", False),
        gripper_kinematic=gripper_kinematic,
        gripper_mimic_kinematic_only=getattr(
            assembly_spec, "gripper_mimic_kinematic_only", False
        ),
        gripper_mimic_drive=bool(gripper_mimic_drive),
        full_kinematic=full_kinematic,
        gripper_mimic_updates=mimic_updates,
        kinematic_max_qvel=kinematic_qvel,
        gripper_kinematic_max_qvel=0.8,
        kinematic_update_qvel=bool(getattr(assembly_spec, "kinematic_update_qvel", True)),
        stiffness=k,
        damping=d,
        force_limit=f,
        friction=friction,
        use_delta=False,
        interpolate=pd_interpolate,
        normalize_action=False,
        drive_modes=drive_modes,
    )
    return PDJointPosController(config, articulation, control_freq, sim_freq)
