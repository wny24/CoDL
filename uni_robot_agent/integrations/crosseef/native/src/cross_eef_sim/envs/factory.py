"""Environment factory for creating environments by task name."""

from typing import Any

from cross_eef_sim.registry import REGISTERED_ENVS, get_env_class
from cross_eef_sim.utils.robots import list_available_robots

# Sentinel: caller did not specify robot_combination; use each task's default.
_ROBOT_COMBINATION_UNSPECIFIED = object()


class EnvironmentFactory:
    """Factory for creating bimanual manipulation environments."""

    def create_env(
        self,
        task_name: str,
        robot_combination: str | None | object = _ROBOT_COMBINATION_UNSPECIFIED,
        left_robot_combination: str | None = None,
        right_robot_combination: str | None = None,
        robot_base_positions: list[tuple[float, float, float]] | None = None,
        controller_type: str = "pd",
        **env_kwargs: Any,
    ):
        """
        Create environment instance.

        Args:
            task_name: Name of task (e.g. "BimanualBoxCleanup")
            robot_combination: xarm7+ee assembly name, e.g. "xarm7_g2_gripper",
                "xarm7_xhand". None to disable robots.
            left_robot_combination: Optional left-side assembly id for heterogeneous
                bimanual loading.
            right_robot_combination: Optional right-side assembly id for heterogeneous
                bimanual loading.
            robot_base_positions: Optional [(x,y,z), ...] for each robot base.
            controller_type: ``\"pd\"`` or ``\"kinematic\"`` (passed to agent loader).
            compensate_passive_force: If True, apply gravity/Coriolis compensation each
                physics substep (default: True for ``pd``, False for ``kinematic``).
            control_freq: Control commands per second (Hz); see ``BimanualBaseEnv``.
            sim_timestep: Physics step in seconds; should match ``1 / scene_hz``.
            **env_kwargs: Remaining kwargs forwarded to the task / ``BimanualBaseEnv``.

        Returns:
            Environment instance
        """
        env_class = get_env_class(task_name)
        if env_class is None:
            from cross_eef_sim.envs import tasks  # noqa: F401 - trigger registration

            env_class = get_env_class(task_name)
        if env_class is None:
            raise ValueError(
                f"Task '{task_name}' not found. Available: {self.list_available_tasks()}"
            )
        init_kwargs: dict[str, Any] = {
            "left_robot_combination": left_robot_combination,
            "right_robot_combination": right_robot_combination,
            "robot_base_positions": robot_base_positions,
            "controller_type": controller_type,
            **env_kwargs,
        }
        if robot_combination is not _ROBOT_COMBINATION_UNSPECIFIED:
            init_kwargs["robot_combination"] = robot_combination
        return env_class(**init_kwargs)

    def list_available_tasks(self) -> list[str]:
        """List all registered task names."""
        from cross_eef_sim.envs import tasks  # noqa: F401 - trigger registration

        return sorted(
            name for name in REGISTERED_ENVS.keys() if name.startswith("Bimanual")
        )

    def list_available_robots(self) -> list[str]:
        """List available robot xarm7+ee combinations."""
        return list_available_robots()
