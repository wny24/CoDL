"""
Load robot assemblies into SAPIEN scene.

Supports both raw articulation loading and agent loading (with controller).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import sapien

logger = logging.getLogger(__name__)

from cross_eef_sim.agents.assemblies import get_assembly  # noqa: E402
from cross_eef_sim.agents.base import Side  # noqa: E402
from cross_eef_sim.agents.base_agent import BaseAgent, build_pd_joint_pos_controller  # noqa: E402


_HAND_LINK_PREFIXES = (
    "thumb_",
    "index_",
    "middle_",
    "ring_",
    "pinky_",
    # XHand/XHand Pro use vendor-prefixed link names. Without these entries,
    # their dense adjacent finger collision meshes collide with one another and
    # PhysX drives the fingers into a high-velocity oscillation even when the
    # commanded target is perfectly constant.
    "left_hand_",
    "right_hand_",
)
_HAND_LINK_NAMES = {
    "base",
    "thumb_base",
    "link7",
    "xarm_gripper_base_link",
    "left_outer_knuckle",
    "left_inner_knuckle",
    "left_finger",
    "right_outer_knuckle",
    "right_inner_knuckle",
    "right_finger",
    "panda_hand",
    "panda_hand_tcp",
    "panda_leftfinger",
    "panda_rightfinger",
    "panda_leftfinger_tip",
    "panda_rightfinger_tip",
    "stick_mount",
    "stick",
    "stick_tip",
}


def _srdf_for_urdf(urdf_path: Path) -> Path | None:
    """Return sibling SRDF path when available."""
    srdf_path = urdf_path.with_suffix(".srdf")
    return srdf_path if srdf_path.exists() else None


def _is_hand_link_name(name: str) -> bool:
    return name in _HAND_LINK_NAMES or name.startswith(_HAND_LINK_PREFIXES)


def _apply_hand_self_collision_filter(robot: sapien.Articulation) -> None:
    """Disable dense hand self-collision constraints via collision groups."""
    for link in robot.get_links():
        if not _is_hand_link_name(link.name):
            continue
        for shape in link.get_collision_shapes():
            # Keep hand-object contacts while suppressing hand-hand self contacts.
            shape.set_collision_groups([1, 0, 0, 0])


def _apply_hand_high_friction_material(
    robot: sapien.Articulation,
    scene: sapien.Scene,
    static_friction: float = 1.2,
    dynamic_friction: float = 1.0,
    restitution: float = 0.0,
    contact_link_names: set[str] | None = None,
    patch_radius: float | None = None,
    min_patch_radius: float | None = None,
) -> None:
    """Set high-friction PhysicalMaterial on hand collision shapes for better grip."""
    material = scene.create_physical_material(
        static_friction=static_friction,
        dynamic_friction=dynamic_friction,
        restitution=restitution,
    )
    for link in robot.get_links():
        if contact_link_names is not None:
            if link.name not in contact_link_names:
                continue
        elif not _is_hand_link_name(link.name):
            continue
        for shape in link.get_collision_shapes():
            try:
                shape.set_physical_material(material)
                if patch_radius is not None:
                    shape.set_patch_radius(float(patch_radius))
                if min_patch_radius is not None:
                    shape.set_min_patch_radius(float(min_patch_radius))
            except Exception:
                continue


_GRIPPER_ASSEMBLIES = frozenset({"xarm7_g2_gripper"})


def _hand_friction_for_assembly(assembly_id: str) -> tuple[float, float, float]:
    """Return static/dynamic/restitution for robot hand collision material."""
    if assembly_id in _GRIPPER_ASSEMBLIES:
        return 20.0, 20.0, 0.0
    if "gripper" in assembly_id:
        return 3.0, 2.5, 0.0
    return 1.2, 1.0, 0.0


def _hand_contact_link_names_for_assembly(assembly_id: str) -> set[str] | None:
    """Return links that should receive tuned hand-object contact material."""
    if assembly_id in _GRIPPER_ASSEMBLIES:
        return {"left_finger", "right_finger"}
    if assembly_id == "xarm7_panda_gripper":
        return {"panda_leftfinger", "panda_rightfinger"}
    if assembly_id == "xarm7_stick":
        return {"stick"}
    if assembly_id == "xarm7_screwdriver":
        return {"screwdriver_link"}
    return None


def _hand_contact_patch_for_assembly(assembly_id: str) -> tuple[float, float] | None:
    """Return patch/min_patch radii for stable gripper pad friction."""
    if assembly_id in _GRIPPER_ASSEMBLIES:
        return 0.1, 0.1
    return None


def _tune_articulation_collision_margin(
    robot: sapien.Articulation,
    contact_offset: float = 0.003,
    rest_offset: float = 0.0,
) -> None:
    """Reduce collision margin so contacts happen closer to visual geometry."""
    co = float(max(contact_offset, rest_offset + 1e-4))
    ro = float(rest_offset)
    for link in robot.get_links():
        for shape in link.get_collision_shapes():
            try:
                shape.set_rest_offset(ro)
                shape.set_contact_offset(co)
            except Exception:
                continue


def load_assembly_into_scene(
    scene: sapien.Scene,
    assembly_id: str,
    base_positions: list[tuple[float, float, float]] | None = None,
    table_top_z: float = 0.725,
    sides: tuple[Side, ...] = (Side.LEFT, Side.RIGHT),
) -> list[sapien.Articulation]:
    """
    Load robot assembly (left, right, or both) into scene.

    Args:
        scene: SAPIEN scene
        assembly_id: e.g. "xarm7_ability", "xarm7_g2_gripper"
        base_positions: [(x,y,z), ...] per side. If None, uses defaults.
        table_top_z: Table top z for default placement
        sides: Which sides to load (e.g. (Side.LEFT,) for single arm)

    Returns:
        List of Articulation (one per side)
    """
    spec = get_assembly(assembly_id)
    if spec is None:
        return []

    loader = scene.create_urdf_loader()
    loader.fix_root_link = True

    base_z = table_top_z + 0.01
    if base_positions is None:
        if len(sides) == 1:
            base_positions = [(0.5, 0.0, base_z)]
        else:
            base_positions = [
                (0.48, -0.35, base_z),
                (0.48, 0.35, base_z),
            ]

    robots: list[sapien.Articulation] = []
    for idx, side in enumerate(sides):
        urdf_path = spec.urdf_for_side(side)
        if not urdf_path.exists():
            continue
        try:
            srdf_path = _srdf_for_urdf(urdf_path)
            if srdf_path is not None:
                robot = loader.load(str(urdf_path), str(srdf_path))
            else:
                robot = loader.load(str(urdf_path))
            if robot is None:
                continue
        except Exception as exc:
            logger.warning("Failed to load %s: %s", urdf_path, exc)
            continue

        pos = base_positions[idx] if idx < len(base_positions) else (0.0, 0.0, base_z)
        robot.set_root_pose(sapien.Pose(list(pos), [1, 0, 0, 0]))
        _tune_articulation_collision_margin(robot)
        _apply_hand_self_collision_filter(robot)
        static_friction, dynamic_friction, restitution = _hand_friction_for_assembly(
            assembly_id
        )
        contact_links = _hand_contact_link_names_for_assembly(assembly_id)
        contact_patch = _hand_contact_patch_for_assembly(assembly_id)
        _apply_hand_high_friction_material(
            robot,
            scene,
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
            restitution=restitution,
            contact_link_names=contact_links,
            patch_radius=contact_patch[0] if contact_patch is not None else None,
            min_patch_radius=contact_patch[1] if contact_patch is not None else None,
        )

        qpos = robot.get_qpos()
        if qpos is not None and len(qpos) > 0:
            default = spec.default_qpos_for_side(side)
            q = [0.0] * len(qpos)
            for j in range(min(len(default), spec.arm_dof, len(q))):
                q[j] = default[j]
            qlimits = robot.get_qlimits()
            if qlimits is not None:
                lim = np.asarray(qlimits)
                if lim.ndim == 1:
                    lim = lim.reshape(-1, 2)
                for j in range(spec.arm_dof, len(q)):
                    if j < len(lim):
                        lo, hi = float(lim[j, 0]), float(lim[j, 1])
                        if assembly_id in _GRIPPER_ASSEMBLIES:
                            # G2 URDF convention: lower is open, upper is closed.
                            q[j] = lo
                        elif assembly_id == "xarm7_panda_gripper":
                            # Panda URDF convention: lower is closed, upper is open.
                            q[j] = hi
                        else:
                            # Use midpoint for hand joints: valid and more natural than clamp(0)
                            q[j] = 0.5 * (lo + hi)
            robot.set_qpos(q)

            # PD drive per SAPIEN: hold pose under gravity
            # Exclude mimic joints (zero stiffness) so they follow primary; controller won't set their targets
            exclude = set(spec.exclude_joints or [])
            active_joints = robot.get_active_joints()
            target = robot.get_qpos()
            drive_force = float(getattr(spec, "drive_force_limit", 500.0))
            hand_force = (
                float(spec.hand_force_limit)
                if spec.hand_force_limit is not None
                else drive_force
            )
            wrist_start = spec.arm_dof - getattr(spec, "wrist_joints", 2)
            arm_k = (
                spec.arm_stiffness
                if spec.arm_stiffness is not None
                else spec.drive_stiffness
            )
            arm_d = (
                spec.arm_damping if spec.arm_damping is not None else spec.drive_damping
            )
            for j, joint in enumerate(active_joints):
                if j < len(target):
                    if joint.name in exclude:
                        joint.set_drive_property(stiffness=0.0, damping=0.0)
                    else:
                        if j >= spec.arm_dof:
                            fl = hand_force
                            k = (
                                spec.hand_stiffness
                                if spec.hand_stiffness is not None
                                else spec.drive_stiffness
                            )
                            d = (
                                spec.hand_damping
                                if spec.hand_damping is not None
                                else spec.drive_damping
                            )
                        elif j >= wrist_start:
                            fl = (
                                float(spec.wrist_force_limit)
                                if spec.wrist_force_limit is not None
                                else drive_force
                            )
                            k = (
                                float(spec.wrist_stiffness)
                                if spec.wrist_stiffness is not None
                                else arm_k
                            )
                            d = (
                                float(spec.wrist_damping)
                                if spec.wrist_damping is not None
                                else arm_d
                            )
                        else:
                            fl = drive_force
                            k = arm_k
                            d = arm_d
                        joint.set_drive_property(
                            stiffness=k,
                            damping=d,
                            force_limit=fl,
                        )
                        joint.set_drive_target(target[j])

        robots.append(robot)

    return robots


def load_agents_into_scene(
    scene: sapien.Scene,
    assembly_id: str,
    control_freq: float = 20.0,
    sim_freq: float = 1.0 / 240.0,
    base_positions: list[tuple[float, float, float]] | None = None,
    table_top_z: float = 0.725,
    sides: tuple[Side, ...] = (Side.LEFT, Side.RIGHT),
    controller_type: str = "pd",
) -> list[BaseAgent]:
    """
    Load robot assembly and wrap each as BaseAgent with PD controller.

    Returns:
        List of BaseAgent (one per side).
    """
    robots = load_assembly_into_scene(
        scene, assembly_id, base_positions, table_top_z, sides
    )
    spec = get_assembly(assembly_id)
    if spec is None:
        return []

    full_kinematic = controller_type == "kinematic"
    agents: list[BaseAgent] = []
    for idx, robot in enumerate(robots):
        side = sides[idx] if idx < len(sides) else None
        controller = build_pd_joint_pos_controller(
            robot, spec, control_freq, sim_freq, full_kinematic=full_kinematic
        )
        controller.set_drive_property()
        controller.reset()
        side_name = "left" if side == Side.LEFT else "right" if side == Side.RIGHT else str(idx)
        name = f"{assembly_id}_{side_name}"
        agents.append(BaseAgent(robot, controller, control_freq, name=name))
    return agents


def load_mixed_agents_into_scene(
    scene: sapien.Scene,
    *,
    left_assembly_id: str,
    right_assembly_id: str,
    control_freq: float = 20.0,
    sim_freq: float = 1.0 / 240.0,
    base_positions: list[tuple[float, float, float]] | None = None,
    table_top_z: float = 0.725,
    controller_type: str = "pd",
) -> tuple[BaseAgent | None, BaseAgent | None]:
    """Load a bimanual pair whose left and right EEF assemblies differ."""

    if base_positions is None:
        base_z = table_top_z + 0.01
        base_positions = [(0.48, -0.35, base_z), (0.48, 0.35, base_z)]
    left_base = [base_positions[0]]
    right_base = [base_positions[1] if len(base_positions) > 1 else base_positions[0]]
    left_agents = load_agents_into_scene(
        scene,
        assembly_id=left_assembly_id,
        control_freq=control_freq,
        sim_freq=sim_freq,
        base_positions=left_base,
        table_top_z=table_top_z,
        sides=(Side.LEFT,),
        controller_type=controller_type,
    )
    right_agents = load_agents_into_scene(
        scene,
        assembly_id=right_assembly_id,
        control_freq=control_freq,
        sim_freq=sim_freq,
        base_positions=right_base,
        table_top_z=table_top_z,
        sides=(Side.RIGHT,),
        controller_type=controller_type,
    )
    left = left_agents[0] if left_agents else None
    right = right_agents[0] if right_agents else None
    return left, right
