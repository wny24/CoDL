"""
Base controller and composite controllers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Type

import numpy as np
from gymnasium import spaces

from cross_eef_sim.agents.utils import (
    clip_and_scale_action_to_physical,
    flatten_action_spaces,
    get_active_joint_indices,
    get_joints_by_names,
    normalize_action_space,
    physical_action_to_normalized,
)

if TYPE_CHECKING:
    import sapien


@dataclass
class ControllerConfig:
    """Base controller configuration."""

    joint_names: list[str]
    """Names of joints to control."""
    controller_cls: Optional[Type["BaseController"]] = None  # Set by subclass


class BaseController:
    """
    Base class for robot controllers.

    Maps actions to joint targets. Subclasses implement set_drive_property,
    set_action, before_simulation_step.
    """

    sets_target_qpos: bool = False
    sets_target_qvel: bool = False

    def __init__(
        self,
        config: ControllerConfig,
        articulation: "sapien.Articulation",
        control_freq: float,
        sim_freq: float | None = None,
    ):
        """
        Args:
            control_freq: Control commands per second (Hz).
            sim_freq: Simulation **timestep in seconds** (e.g. 1/240 for 240 Hz physics).
        """
        self.config = config
        self.articulation = articulation
        self._control_freq = control_freq
        self._sim_timestep = sim_freq or (1.0 / 240.0)
        self._sim_steps = max(1, int(1.0 / (control_freq * self._sim_timestep)))

        self._normalize_action = bool(getattr(config, "normalize_action", False))
        self._original_single_action_exposed: spaces.Box | None = None
        self._action_space_low: np.ndarray | None = None
        self._action_space_high: np.ndarray | None = None

        self._initialize_joints()
        self._initialize_action_space()
        if self._normalize_action:
            self._clip_and_scale_action_space()
        self.action_space = self.single_action_space

    def _initialize_joints(self) -> None:
        joint_names = self.config.joint_names
        self.joints = get_joints_by_names(self.articulation, joint_names)
        self.active_joint_indices = get_active_joint_indices(
            self.articulation, joint_names
        )

    def _initialize_action_space(self) -> None:
        raise NotImplementedError

    def _clip_and_scale_action_space(self) -> None:
        """Expose [-1,1] Box to the env; keep physical bounds for denormalization."""
        if not isinstance(self.single_action_space, spaces.Box):
            raise TypeError(
                "normalize_action=True requires a gymnasium.spaces.Box single_action_space"
            )
        low = np.asarray(self.single_action_space.low, dtype=np.float64)
        high = np.asarray(self.single_action_space.high, dtype=np.float64)
        if not np.all(np.isfinite(low) & np.isfinite(high)):
            raise ValueError(
                "normalize_action=True requires finite low/high on every action dimension "
                "(set explicit lower/upper in config or disable normalize_action)."
            )
        self._original_single_action_exposed = self.single_action_space
        self._action_space_low = low.astype(np.float32)
        self._action_space_high = high.astype(np.float32)
        self.single_action_space = normalize_action_space(self.single_action_space)

    def _denormalize_action_if_needed(self, action: np.ndarray) -> np.ndarray:
        """If normalize_action is enabled, map from [-1, 1] to physical joint command space."""
        if not self._normalize_action:
            return np.asarray(action, dtype=np.float32)
        if self._action_space_low is None or self._action_space_high is None:
            raise RuntimeError(
                "normalize_action is set but action bounds were not initialized"
            )
        return clip_and_scale_action_to_physical(
            action, self._action_space_low, self._action_space_high
        )

    @property
    def uses_normalized_actions(self) -> bool:
        """True if ``env.step`` / ``set_action`` expects values in ``[-1, 1]`` per DOF."""
        return self._normalize_action

    def get_physical_action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Low/high vectors for **physical** joint commands (rad / m).

        When ``uses_normalized_actions`` is False, matches ``single_action_space`` bounds.
        """
        if self._normalize_action:
            if self._action_space_low is None or self._action_space_high is None:
                raise RuntimeError("Normalized action space is missing physical bounds")
            return self._action_space_low, self._action_space_high
        sp = self.single_action_space
        return np.asarray(sp.low, dtype=np.float32), np.asarray(
            sp.high, dtype=np.float32
        )

    def policy_action_from_physical(self, physical_action: np.ndarray) -> np.ndarray:
        """Convert a physically-clamped command vector into policy space for ``set_action``."""
        x = np.asarray(physical_action, dtype=np.float32).flatten()
        if not self._normalize_action:
            return x
        if self._action_space_low is None or self._action_space_high is None:
            raise RuntimeError(
                "normalize_action is set but physical bounds are missing"
            )
        return physical_action_to_normalized(
            x, self._action_space_low, self._action_space_high
        )

    @property
    def qpos(self) -> np.ndarray:
        """Current joint positions (controlled joints only)."""
        full = self.articulation.get_qpos()
        if full is None:
            return np.array([], dtype=np.float32)
        return np.asarray(full)[self.active_joint_indices].astype(np.float32)

    @property
    def qvel(self) -> np.ndarray:
        """Current joint velocities (controlled joints only)."""
        full = self.articulation.get_qvel()
        if full is None:
            return np.array([], dtype=np.float32)
        return np.asarray(full)[self.active_joint_indices].astype(np.float32)

    def set_drive_property(self) -> None:
        """Set joint drive properties. Override in subclasses."""
        raise NotImplementedError

    def reset(self) -> None:
        """Reset controller state. Override if needed."""

    def set_action(self, action: np.ndarray) -> None:
        """Set action to execute. Override in subclasses."""
        raise NotImplementedError

    def before_simulation_step(self) -> None:
        """Called before each simulation step within a control step."""

    def get_state(self) -> dict[str, Any]:
        """Get controller state for serialization."""
        return {}

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore controller state."""


class CombinedController(BaseController):
    """Flattened view of multiple sub-controllers."""

    def __init__(
        self,
        configs: dict[str, ControllerConfig],
        articulation: "sapien.Articulation",
        control_freq: float,
        sim_freq: float | None = None,
    ):
        """
        Args:
            control_freq: Control commands per second (Hz).
            sim_freq: Simulation timestep in seconds (passed to each sub-controller).
        """
        self.configs = configs
        self.articulation = articulation
        self._control_freq = control_freq
        self._sim_timestep = sim_freq or (1.0 / 240.0)
        self._sim_steps = max(1, int(1.0 / (control_freq * self._sim_timestep)))

        self.controllers: dict[str, BaseController] = {}
        for uid, cfg in configs.items():
            self.controllers[uid] = cfg.controller_cls(
                cfg, articulation, control_freq, sim_freq
            )

        self._initialize_action_space()
        self._initialize_joints()
        self.action_space = self.single_action_space

        self.sets_target_qpos = any(
            c.sets_target_qpos for c in self.controllers.values()
        )
        self.sets_target_qvel = any(
            c.sets_target_qvel for c in self.controllers.values()
        )

    @property
    def uses_normalized_actions(self) -> bool:
        return any(c.uses_normalized_actions for c in self.controllers.values())

    def get_physical_action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lows: list[np.ndarray] = []
        highs: list[np.ndarray] = []
        for uid in self.controllers:
            lo, hi = self.controllers[uid].get_physical_action_bounds()
            lows.append(np.asarray(lo, dtype=np.float32))
            highs.append(np.asarray(hi, dtype=np.float32))
        return np.hstack(lows), np.hstack(highs)

    def policy_action_from_physical(self, physical_action: np.ndarray) -> np.ndarray:
        physical_action = np.asarray(physical_action, dtype=np.float32).flatten()
        expected = int(self.single_action_space.shape[0])
        if physical_action.shape[0] != expected:
            raise ValueError(
                f"CombinedController: expected {expected} dims, got {physical_action.shape[0]}"
            )
        parts: list[np.ndarray] = []
        for uid, c in self.controllers.items():
            start, end = self.action_mapping[uid]
            parts.append(c.policy_action_from_physical(physical_action[start:end]))
        return np.concatenate(parts)

    def _initialize_action_space(self) -> None:
        spaces_dict = {
            uid: c.single_action_space for uid, c in self.controllers.items()
        }
        self.single_action_space, self.action_mapping = flatten_action_spaces(
            spaces_dict
        )

    def _initialize_joints(self) -> None:
        self.joints = []
        self.active_joint_indices = []
        for c in self.controllers.values():
            self.joints.extend(c.joints)
            self.active_joint_indices.extend(c.active_joint_indices)
        self.active_joint_indices = np.array(self.active_joint_indices, dtype=np.int32)

    def set_drive_property(self) -> None:
        for c in self.controllers.values():
            c.set_drive_property()

    def reset(self) -> None:
        for c in self.controllers.values():
            c.reset()

    def set_action(self, action: np.ndarray) -> None:
        action = np.asarray(action, dtype=np.float32).flatten()
        for uid, c in self.controllers.items():
            start, end = self.action_mapping[uid]
            c.set_action(action[start:end])

    def before_simulation_step(self) -> None:
        for c in self.controllers.values():
            c.before_simulation_step()

    def get_state(self) -> dict[str, Any]:
        out = {}
        for uid, c in self.controllers.items():
            s = c.get_state()
            if s:
                out[uid] = s
        return out

    def set_state(self, state: dict[str, Any]) -> None:
        for uid, c in self.controllers.items():
            c.set_state(state.get(uid, {}))
