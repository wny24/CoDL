"""
Robot loading - delegates to agents module.

Supports both raw articulation loading and agent loading (with controller).
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import sapien

from cross_eef_sim.agents import (
    get_assembly,
    list_assemblies,
    load_agents_into_scene,
    load_assembly_into_scene,
    load_mixed_agents_into_scene,
)
from cross_eef_sim.agents.base import Side
from cross_eef_sim.agents.base_bimanual import BimanualAgent


def list_available_robots() -> list[str]:
    """List available robot assembly ids."""
    return list_assemblies()


def get_robot_urdf_paths(robot_combination: str) -> list[Path]:
    """
    Get URDF path(s) for a robot combination.

    Returns:
        [left_path, right_path] for bimanual assemblies.
    """
    spec = get_assembly(robot_combination)
    if spec is None:
        return []
    return [spec.urdf_for_side(Side.LEFT), spec.urdf_for_side(Side.RIGHT)]


def load_robots_into_scene(
    scene: sapien.Scene,
    robot_combination: str | None,
    left_robot_combination: str | None = None,
    right_robot_combination: str | None = None,
    base_positions: list[tuple[float, float, float]] | None = None,
    table_top_z: float = 0.725,
    control_freq: float = 20.0,
    sim_freq: float = 240.0,
    use_agent: bool = True,
    controller_type: str = "pd",
) -> Union[list[sapien.Articulation], BimanualAgent]:
    """
    Load robot(s) into scene.

    Args:
        scene: SAPIEN scene
        robot_combination: e.g. "xarm7_ability", "xarm7_g2_gripper"
        left_robot_combination/right_robot_combination: optional per-side assembly
            ids for heterogeneous bimanual loading. When omitted, both sides use
            ``robot_combination``.
        base_positions: Optional [(x,y,z), ...] per robot
        table_top_z: Z of table top for default placement
        control_freq: Control frequency (Hz) when use_agent=True
        sim_freq: Simulation frequency (Hz). Should match scene timestep (1/timestep).
        use_agent: If True, return BimanualAgent with controllers; else raw list

    Returns:
        BimanualAgent (if use_agent) or list of Articulation
    """
    left_id = left_robot_combination or robot_combination
    right_id = right_robot_combination or robot_combination
    if left_id is None and right_id is None:
        return BimanualAgent() if use_agent else []
    if left_id is None or right_id is None:
        raise ValueError("Both left and right robot combinations must be set for bimanual loading")
    is_mixed = left_id != right_id
    if use_agent:
        if is_mixed:
            left, right = load_mixed_agents_into_scene(
                scene,
                left_assembly_id=left_id,
                right_assembly_id=right_id,
                control_freq=control_freq,
                sim_freq=1.0 / sim_freq,
                base_positions=base_positions,
                table_top_z=table_top_z,
                controller_type=controller_type,
            )
        else:
            agents = load_agents_into_scene(
                scene,
                assembly_id=robot_combination,
                control_freq=control_freq,
                sim_freq=1.0 / sim_freq,
                base_positions=base_positions,
                table_top_z=table_top_z,
                sides=(Side.LEFT, Side.RIGHT),
                controller_type=controller_type,
            )
            left = agents[0] if len(agents) > 0 else None
            right = agents[1] if len(agents) > 1 else None
        return BimanualAgent(left=left, right=right)

    if is_mixed:
        left, right = load_mixed_agents_into_scene(
            scene,
            left_assembly_id=left_id,
            right_assembly_id=right_id,
            control_freq=control_freq,
            sim_freq=1.0 / sim_freq,
            base_positions=base_positions,
            table_top_z=table_top_z,
            controller_type=controller_type,
        )
        return [a.robot for a in (left, right) if a is not None]

    return load_assembly_into_scene(
        scene,
        assembly_id=robot_combination,
        base_positions=base_positions,
        table_top_z=table_top_z,
        sides=(Side.LEFT, Side.RIGHT),
    )
