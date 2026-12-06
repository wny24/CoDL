"""
Bimanual agent: wraps left/right BaseAgent with unified interface.

Follows ManiSkill MultiAgent pattern for bimanual setups.
"""

from __future__ import annotations

import numpy as np
import sapien
from gymnasium import spaces

from cross_eef_sim.agents.base_agent import BaseAgent


class BimanualAgent:
    """
    Holds left and right BaseAgent with unified action interface.

    - set_action(flat_action): split action and pass to each agent
    - before_simulation_step(): call on each agent
    - action_space: flattened Box of left + right
    - robots: list of underlying articulations (for compatibility)
    """

    def __init__(
        self,
        left: BaseAgent | None = None,
        right: BaseAgent | None = None,
    ):
        self.left = left
        self.right = right
        self._agents: list[BaseAgent] = [a for a in (left, right) if a is not None]
        self._action_dim = sum(a.action_dim for a in self._agents)

    @property
    def agents(self) -> list[BaseAgent]:
        """List of non-None agents."""
        return self._agents

    @property
    def robots(self) -> list["sapien.Articulation"]:
        """List of articulations (for backward compatibility)."""
        return [a.robot for a in self._agents]

    @property
    def action_dim(self) -> int:
        """Total action dimension (left + right concatenated)."""
        return self._action_dim

    @property
    def action_space(self) -> spaces.Box:
        """Flattened action space."""
        if not self._agents:
            return spaces.Box(
                low=np.array([]), high=np.array([]), shape=(0,), dtype=np.float32
            )
        lows = []
        highs = []
        for a in self._agents:
            sp = a.controller.single_action_space
            lows.append(np.asarray(sp.low))
            highs.append(np.asarray(sp.high))
        return spaces.Box(
            low=np.hstack(lows),
            high=np.hstack(highs),
            shape=(self._action_dim,),
            dtype=np.float32,
        )

    @property
    def uses_normalized_actions(self) -> bool:
        """True if any arm expects ``[-1, 1]`` policy actions."""
        return any(a.uses_normalized_actions for a in self._agents)

    def get_physical_action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Stacked physical low/high for the full bimanual command vector."""
        if not self._agents:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
        lows = []
        highs = []
        for a in self._agents:
            lo, hi = a.get_physical_action_bounds()
            lows.append(np.asarray(lo, dtype=np.float32))
            highs.append(np.asarray(hi, dtype=np.float32))
        return np.hstack(lows), np.hstack(highs)

    def policy_action_from_physical(self, physical_action: np.ndarray) -> np.ndarray:
        """Convert physically-clamped [left||right] command into policy space for ``env.step``."""
        physical_action = np.asarray(physical_action, dtype=np.float32).flatten()
        if physical_action.shape[0] != self._action_dim:
            raise ValueError(
                f"Expected action length {self._action_dim}, got {physical_action.shape[0]}"
            )
        parts: list[np.ndarray] = []
        offset = 0
        for a in self._agents:
            n = a.action_dim
            parts.append(
                a.policy_action_from_physical(physical_action[offset : offset + n])
            )
            offset += n
        return np.concatenate(parts)

    def set_action(self, action: np.ndarray) -> None:
        """Set action for both arms. Action is [left_action, right_action] concatenated."""
        action = np.asarray(action, dtype=np.float32).flatten()
        offset = 0
        for a in self._agents:
            n = a.action_dim
            a.set_action(action[offset : offset + n])
            offset += n

    def before_simulation_step(self) -> None:
        """Call before each simulation step."""
        for a in self._agents:
            a.before_simulation_step()

    def get_qpos(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """(left_qpos, right_qpos) for compatibility."""
        lq = self.left.robot.get_qpos() if self.left else None
        rq = self.right.robot.get_qpos() if self.right else None
        return (
            np.array(lq) if lq is not None else None,
            np.array(rq) if rq is not None else None,
        )

    def set_qpos(
        self,
        left: np.ndarray | None = None,
        right: np.ndarray | None = None,
    ) -> None:
        """Set joint positions per arm (for compatibility)."""
        if self.left is not None and left is not None:
            self.left.robot.set_qpos(left)
        if self.right is not None and right is not None:
            self.right.robot.set_qpos(right)

    def get_proprioception(self) -> dict:
        """Aggregated proprioception from all agents."""
        out = {"left": {}, "right": {}}
        if self.left:
            out["left"] = self.left.get_proprioception()
        if self.right:
            out["right"] = self.right.get_proprioception()
        return out

    def get_state(self) -> dict:
        """Get full state for serialization/replay."""
        out = {}
        if self.left:
            out["left"] = self._agent_state_to_serializable(self.left.get_state())
        if self.right:
            out["right"] = self._agent_state_to_serializable(self.right.get_state())
        return out

    def set_state(self, state: dict) -> None:
        """Restore state from serialized form."""
        if self.left and "left" in state:
            self.left.set_state(
                self._serializable_to_agent_state(state["left"]),
                ignore_controller=False,
            )
        if self.right and "right" in state:
            self.right.set_state(
                self._serializable_to_agent_state(state["right"]),
                ignore_controller=False,
            )

    @staticmethod
    def _agent_state_to_serializable(s: dict) -> dict:
        """Convert agent state to JSON/numpy-serializable form."""
        out = {}
        for k, v in s.items():
            if k == "robot_root_pose":
                p = v.p
                q = v.q
                out[k] = {"p": np.asarray(p), "q": np.asarray(q)}
            elif isinstance(v, np.ndarray):
                out[k] = np.asarray(v)
            else:
                out[k] = v
        return out

    @staticmethod
    def _serializable_to_agent_state(s: dict) -> dict:
        """Convert serialized form back to agent state."""
        out = {}
        for k, v in s.items():
            if k == "robot_root_pose":
                out[k] = sapien.Pose(
                    np.asarray(v["p"]),
                    np.asarray(v["q"]),
                )
            else:
                out[k] = np.asarray(v) if isinstance(v, (list, tuple)) else v
        return out
