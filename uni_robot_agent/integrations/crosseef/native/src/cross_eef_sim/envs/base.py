"""Base environment for bimanual manipulation tasks."""

from __future__ import annotations

import os
import types
from typing import Any

import numpy as np
import sapien
from sapien.utils import Viewer

from cross_eef_sim.dataset.privileged_info import empty_privileged_dict
from cross_eef_sim.utils.placement import SequentialCompositeSampler
from cross_eef_sim.utils.robots import load_robots_into_scene


def _render_disabled() -> bool:
    return os.environ.get("CROSS_EEF_SIM_NO_RENDER", "0").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


_VISUAL_BUILDER_METHODS = (
    "add_box_visual",
    "add_capsule_visual",
    "add_cylinder_visual",
    "add_plane_visual",
    "add_sphere_visual",
    "add_visual_from_file",
)


def _noop_visual_builder_method(self, *args, **kwargs):
    return self


def _noop_scene_render_method(self, *args, **kwargs):
    return None


def _disable_builder_visuals(builder):
    for method_name in _VISUAL_BUILDER_METHODS:
        if hasattr(builder, method_name):
            setattr(
                builder,
                method_name,
                types.MethodType(_noop_visual_builder_method, builder),
            )
    return builder


def _disable_articulation_builder_visuals(builder):
    create_link_builder = builder.create_link_builder

    def create_link_builder_no_visuals(self, *args, **kwargs):
        link_builder = create_link_builder(*args, **kwargs)
        return _disable_builder_visuals(link_builder)

    builder.create_link_builder = types.MethodType(
        create_link_builder_no_visuals,
        builder,
    )
    return builder


def _patch_headless_scene(scene: sapien.Scene) -> sapien.Scene:
    create_actor_builder = scene.create_actor_builder

    def create_actor_builder_no_visuals(self, *args, **kwargs):
        builder = create_actor_builder(*args, **kwargs)
        return _disable_builder_visuals(builder)

    scene.create_actor_builder = types.MethodType(
        create_actor_builder_no_visuals,
        scene,
    )

    create_articulation_builder = scene.create_articulation_builder

    def create_articulation_builder_no_visuals(self, *args, **kwargs):
        builder = create_articulation_builder(*args, **kwargs)
        return _disable_articulation_builder_visuals(builder)

    scene.create_articulation_builder = types.MethodType(
        create_articulation_builder_no_visuals,
        scene,
    )

    create_urdf_loader = scene.create_urdf_loader

    def create_urdf_loader_no_visuals(self, *args, **kwargs):
        loader = create_urdf_loader(*args, **kwargs)
        build_link = loader._build_link

        def build_link_no_visuals(self, link, link_builder):
            visuals = getattr(link, "visuals", None)
            if visuals is None:
                return build_link(link, link_builder)
            link.visuals = []
            try:
                return build_link(link, link_builder)
            finally:
                link.visuals = visuals

        loader._build_link = types.MethodType(build_link_no_visuals, loader)
        return loader

    scene.create_urdf_loader = types.MethodType(create_urdf_loader_no_visuals, scene)
    scene.add_directional_light = types.MethodType(_noop_scene_render_method, scene)
    scene.add_point_light = types.MethodType(_noop_scene_render_method, scene)
    scene.set_ambient_light = types.MethodType(_noop_scene_render_method, scene)
    scene.update_render = types.MethodType(_noop_scene_render_method, scene)
    return scene


class BimanualBaseEnv:
    """
    Base class for bimanual manipulation environments.

    Subclasses must implement:
    - _load_model(): Build scene, arena, objects
    - _get_placement_initializer(): Create placement_initializer
    - _setup_references(): Store object references
    - _check_success(): Task success condition
    - reward(): Reward function
    """

    def __init__(
        self,
        control_freq: float = 20.0,
        horizon: int = 1000,
        sim_timestep: float = 1.0 / 480.0,
        reward_scale: float = 1.0,
        reward_shaping: bool = False,
        deterministic_reset: bool = False,
        env_configuration: str = "bimanual",
        robot_combination: str | None = "xarm7_ability",
        left_robot_combination: str | None = None,
        right_robot_combination: str | None = None,
        robot_base_positions: list[tuple[float, float, float]] | None = None,
        controller_type: str = "pd",
        compensate_passive_force: bool | None = None,
        compensate_coriolis_centrifugal: bool = True,
        **kwargs: Any,
    ):
        if kwargs:
            raise TypeError(
                f"BimanualBaseEnv: unexpected keyword arguments {sorted(kwargs)!r}. "
                "Typo in a parameter name, or a task-specific option was not bound in the task ``__init__``."
            )

        self.control_freq = float(control_freq)
        self.horizon = int(horizon)
        self.sim_timestep = float(sim_timestep)
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping
        self.deterministic_reset = deterministic_reset
        self.env_configuration = env_configuration  # "single-robot" or "bimanual"
        self.robot_combination = robot_combination
        self.left_robot_combination = left_robot_combination
        self.right_robot_combination = right_robot_combination
        self.robot_base_positions = robot_base_positions
        self.controller_type = controller_type
        # Gravity + Coriolis/centrifugal compensation (PhysX internal PD holds pose better).
        if compensate_passive_force is None:
            compensate_passive_force = controller_type == "pd"
        self.compensate_passive_force = bool(compensate_passive_force)
        # SAPIEN compute_passive_force: gravity vs coriolis/centrifugal can be toggled separately.
        self.compensate_coriolis_centrifugal = bool(compensate_coriolis_centrifugal)

        self.scene: sapien.Scene | None = None
        self.robots: list = []
        self.agent = None  # BimanualAgent when use_agent=True
        self.placement_initializer: SequentialCompositeSampler | None = None
        self._step_count = 0
        self._sim_steps_per_control = max(
            1, int(1.0 / (self.control_freq * self.sim_timestep))
        )

    def apply_passive_force_compensation(self) -> None:
        """
        Apply generalized forces to counteract passive dynamics (see SAPIEN basic_robot + pid docs).

        Call once per simulation substep, after controller updates (e.g. ``set_drive_target``)
        and before ``scene.step()``. Internal PhysX PD drives remain active; ``set_qf`` applies
        the feedforward compensation from ``compute_passive_force`` (gravity and optionally
        Coriolis/centrifugal, controlled by ``compensate_coriolis_centrifugal``).

        No-op if ``compensate_passive_force`` is False or there is no agent.
        """
        if not self.compensate_passive_force or self.agent is None:
            return
        for robot in self.agent.robots:
            if robot is None or not hasattr(robot, "compute_passive_force"):
                continue
            qf = robot.compute_passive_force(
                gravity=True,
                coriolis_and_centrifugal=self.compensate_coriolis_centrifugal,
            )
            robot.set_qf(qf)

    def _create_scene(self) -> sapien.Scene:
        """Create and configure SAPIEN scene."""
        if _render_disabled():
            scene = _patch_headless_scene(
                sapien.Scene([sapien.physx.PhysxCpuSystem()])
            )
        else:
            try:
                scene = sapien.Scene()
            except RuntimeError as exc:
                msg = str(exc)
                if "supported physical device" not in msg and "cuda" not in msg.lower():
                    raise
                os.environ["CROSS_EEF_SIM_NO_RENDER"] = "1"
                scene = _patch_headless_scene(
                    sapien.Scene([sapien.physx.PhysxCpuSystem()])
                )
        scene.set_timestep(self.sim_timestep)
        physx_config = scene.physx_system.config
        # CCD reduces tunneling for fast finger-object contacts.
        if hasattr(physx_config, "enable_ccd"):
            physx_config.enable_ccd = True
        # Higher solver iterations to handle complex contacts (e.g. multi-piece
        # assembly, bottle cap threads). Defaults are 4/1 which are too low for
        # contact-rich tasks and lead to jitter or solver divergence.
        if hasattr(physx_config, "solver_position_iterations"):
            physx_config.solver_position_iterations = 12
        if hasattr(physx_config, "solver_velocity_iterations"):
            physx_config.solver_velocity_iterations = 4
        if hasattr(physx_config, "enable_friction_every_iteration"):
            physx_config.enable_friction_every_iteration = True
        scene.add_ground(0)
        scene.set_ambient_light([0.5, 0.5, 0.5])
        # Direction from above-front; point light near origin (above table)
        scene.add_directional_light([0.3, 0.5, -1], [0.5, 0.5, 0.5])
        scene.add_point_light([0.0, 0.0, 1.8], [0.8, 0.8, 0.8])
        return scene

    def _load_model(self) -> None:
        """Load scene model. Subclasses must implement."""
        raise NotImplementedError

    def _get_robot_table_top_z(self) -> float:
        """Z of table top for robot base placement. Override in subclasses."""
        return 0.725

    def _load_robots(self) -> None:
        """Load robots into scene. Called after _load_model."""
        if self.robot_combination is None:
            if self.left_robot_combination is None and self.right_robot_combination is None:
                return
            robot_combination = self.left_robot_combination or self.right_robot_combination
        else:
            robot_combination = self.robot_combination
        left_robot_combination = self.left_robot_combination
        right_robot_combination = self.right_robot_combination
        if robot_combination is None:
            return
        table_z = self._get_robot_table_top_z()
        # ``cross_eef_sim.utils.robots.load_robots_into_scene`` expects simulation rate in Hz here;
        # ``agents.loader.load_agents_into_scene`` then passes timestep ``1/sim_freq`` to controllers.
        sim_freq_hz = 1.0 / self.sim_timestep if self.sim_timestep > 0 else 240.0
        result = load_robots_into_scene(
            self.scene,
            robot_combination,
            left_robot_combination=left_robot_combination,
            right_robot_combination=right_robot_combination,
            base_positions=self.robot_base_positions,
            table_top_z=table_z,
            control_freq=self.control_freq,
            sim_freq=sim_freq_hz,
            use_agent=True,
            controller_type=self.controller_type,
        )
        if hasattr(result, "robots"):
            self.agent = result
            self.robots = result.robots
        else:
            self.robots = result
        self._sync_sim_steps_with_controller()

    def _sync_sim_steps_with_controller(self) -> None:
        """Match env substeps to the loaded agent controller(s) (PD interpolation, etc.)."""
        if self.agent is None:
            return
        ctrl = None
        left = getattr(self.agent, "left", None)
        if left is not None and getattr(left, "controller", None) is not None:
            ctrl = left.controller
        elif getattr(self.agent, "agents", None):
            agents = self.agent.agents
            if agents and getattr(agents[0], "controller", None) is not None:
                ctrl = agents[0].controller
        if ctrl is not None:
            self._sim_steps_per_control = int(ctrl._sim_steps)

    def _get_placement_initializer(self) -> None:
        """Create placement initializer. Subclasses must implement."""
        raise NotImplementedError

    def _setup_references(self) -> None:
        """Set up object references. Subclasses must implement."""
        raise NotImplementedError

    def _reset_internal(self) -> None:
        """Reset object positions from placement sampler."""
        if self.placement_initializer is not None and not self.deterministic_reset:
            placements = self.placement_initializer.sample()
            for pos, quat, obj in placements.values():
                pose = sapien.Pose(pos, quat)
                obj.set_pose(pose)

    def _check_success(self) -> bool:
        """Check task success. Subclasses must implement."""
        raise NotImplementedError

    def reward(self, action: np.ndarray | None = None) -> float:
        """Compute reward. Subclasses must implement."""
        raise NotImplementedError

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict, dict]:
        """Reset environment."""
        if seed is not None:
            np.random.seed(seed)

        self.scene = self._create_scene()
        self._load_model()
        self._load_robots()
        self._setup_references()
        self._reset_internal()
        self._step_count = 0

        obs = self.get_obs()
        info = self._get_info()
        return obs, info

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        """Step environment. Must call reset() before first step()."""
        if self.scene is None:
            raise RuntimeError(
                "Environment not initialized. Call reset() before step()."
            )
        self._apply_action(action)
        for _ in range(self._sim_steps_per_control):
            if self.agent is not None:
                self.agent.before_simulation_step()
            self.apply_passive_force_compensation()
            self.scene.step()

        self._step_count += 1
        obs = self.get_obs()
        reward = self.reward(action)
        terminated = self._check_success()
        truncated = self._step_count >= self.horizon
        info = self._get_info()
        return obs, reward, terminated, truncated, info

    def _apply_action(self, action: np.ndarray) -> None:
        """Apply action to robot(s). Uses agent.set_action when agent is loaded."""
        if self.agent is not None:
            self.agent.set_action(action)

    @property
    def action_space(self):
        """Action space from agent, or empty Box if no agent."""
        if self.agent is not None:
            return self.agent.action_space
        from gymnasium import spaces

        return spaces.Box(low=0.0, high=0.0, shape=(0,), dtype=np.float32)

    def get_obs(self) -> dict:
        """Get observation. Override in subclasses."""
        return {}

    def get_privileged_info(self) -> dict:
        """Oracle object state for logging (not part of policy obs). Override per task."""
        return empty_privileged_dict()

    def _get_info(self) -> dict:
        """Get info dict."""
        return {
            "step": self._step_count,
            "success": self._check_success(),
            "compensate_passive_force": self.compensate_passive_force,
            "compensate_coriolis_centrifugal": self.compensate_coriolis_centrifugal,
            "control_freq": float(self.control_freq),
            "sim_timestep": float(self.sim_timestep),
            "sim_hz": float(1.0 / self.sim_timestep) if self.sim_timestep > 0 else 0.0,
            "sim_steps_per_control": int(self._sim_steps_per_control),
        }

    def get_state(self) -> dict:
        """Get serializable state for replay. Override for full state."""
        state = {"step": self._step_count}
        if self.agent is not None:
            state["agent"] = self.agent.get_state()
        return state

    def set_state(self, state: dict) -> None:
        """Restore state from get_state(). Override for full state restore."""
        self._step_count = state.get("step", 0)
        if self.agent is not None and "agent" in state:
            self.agent.set_state(state["agent"])

    def render(self, viewer: Viewer | None = None) -> Viewer | None:
        """Render scene. Returns viewer if created."""
        if _render_disabled():
            return viewer
        if viewer is None:
            viewer = Viewer()
            viewer.set_scene(self.scene)
        viewer.render()
        return viewer
