"""Robot agent definitions for bimanual manipulation."""

from cross_eef_sim.agents.base import AssemblySpec, Side
from cross_eef_sim.agents.assemblies import (
    ASSEMBLY_REGISTRY,
    get_assembly,
    list_assemblies,
)
from cross_eef_sim.agents.base_agent import BaseAgent, build_pd_joint_pos_controller
from cross_eef_sim.agents.base_bimanual import BimanualAgent
from cross_eef_sim.agents.loader import (
    load_agents_into_scene,
    load_assembly_into_scene,
    load_mixed_agents_into_scene,
)
from cross_eef_sim.agents.controllers import (
    BaseController,
    CombinedController,
    ControllerConfig,
    PDJointPosController,
    PDJointPosControllerConfig,
)

__all__ = [
    "AssemblySpec",
    "Side",
    "BimanualAgent",
    "BaseAgent",
    "BaseController",
    "CombinedController",
    "ControllerConfig",
    "PDJointPosController",
    "PDJointPosControllerConfig",
    "build_pd_joint_pos_controller",
    "ASSEMBLY_REGISTRY",
    "get_assembly",
    "list_assemblies",
    "load_assembly_into_scene",
    "load_agents_into_scene",
    "load_mixed_agents_into_scene",
]
